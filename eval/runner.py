from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure Windows CUDA 12 DLLs and FFmpeg PATH are configured when run directly as CLI
if sys.platform == "win32":
    import site
    for pkg in site.getsitepackages():
        for dname in ("ctranslate2", "nvidia"):
            base = Path(pkg) / dname
            if base.is_dir():
                try:
                    os.add_dll_directory(str(base))
                except Exception:
                    pass
                os.environ["PATH"] = f"{base};{os.environ.get('PATH', '')}"
                for dll_dir in list(base.glob("*/bin")) + list(base.glob("*/lib")):
                    if dll_dir.is_dir():
                        try:
                            os.add_dll_directory(str(dll_dir))
                        except Exception:
                            pass
                        os.environ["PATH"] = f"{dll_dir};{os.environ.get('PATH', '')}"

from app.config import EXPORTS_DIR, ROOT, StudioSettings
from app.models.registry import REGISTRY, resolve_primary_engine_id
from app.services.alignment import align_words_acoustically, unload_mms_aligner, validate_and_repair_word_timings
from app.services.audio import enhance_audio_wav, extract_mono_wav
from app.services.punctuation import restore_punctuation_on_words, unload_punctuation_model
from app.services.script_processor import apply_script_and_correction, resolve_script_mode
from app.services.segmentation import SegmentationConfig, segment_words_into_cues_with_info, unload_stanza_pipelines
from eval.dataset import load_eval_suite
from eval.metrics import evaluate_transcript, word_timing_health


def _run_evaluation_inprocess(
    engines: list[str],
    suite_path: Path | None = None,
    audio_enhancement: str = "auto",
    enable_punctuation: bool = True,
    enable_forced_alignment: bool = True,
    out_path: Path | None = None,
) -> dict[str, Any]:
    cases = load_eval_suite(suite_path) if suite_path else load_eval_suite()
    prepared_cases: list[dict[str, Any]] = []
    report_items: list[dict[str, Any]] = []
    missing_required = 0

    for case_idx, case in enumerate(cases):
        if not case.audio_path:
            report_items.append(
                {
                    "_order": (case_idx, 0),
                    "case_id": case.id,
                    "category": case.category,
                    "status": "template_no_audio",
                    "notes": case.notes,
                }
            )
            continue

        audio_file = case.resolved_audio_path()
        if not audio_file or not audio_file.exists():
            missing_required += 1
            report_items.append(
                {
                    "_order": (case_idx, 0),
                    "case_id": case.id,
                    "category": case.category,
                    "audio_path": case.audio_path,
                    "status": "failed_prerequisite",
                    "error": f"Required benchmark audio file missing: {case.audio_path}",
                }
            )
            continue

        raw_wav, duration, _ = extract_mono_wav(audio_file, use_cache=True)
        asr_wav, quality_report, enh_strategy = enhance_audio_wav(raw_wav, mode=audio_enhancement)
        prepared_cases.append(
            {
                "case_idx": case_idx,
                "case": case,
                "asr_wav": asr_wav,
                "duration": duration,
                "quality_report": quality_report,
                "enh_strategy": enh_strategy,
            }
        )

    tasks: list[tuple[int, int, dict[str, Any], str, str]] = []
    for pitem in prepared_cases:
        for eng_idx, eng_id in enumerate(engines):
            target_id = resolve_primary_engine_id(eng_id, pitem["case"].language)
            tasks.append((pitem["case_idx"], eng_idx, pitem, eng_id, target_id))

    engine_priority = {"whisper": 0, "hinglish_apex": 1, "hinglish_ct2": 2, "indic_conformer": 3}
    tasks.sort(key=lambda t: (engine_priority.get(t[4], 9), t[4], t[0], t[1]))

    staged: list[dict[str, Any]] = []
    asr_cache: dict[tuple[int, str], Any] = {}
    for case_idx, eng_idx, pitem, eng_id, target_id in tasks:
        case = pitem["case"]
        asr_wav = pitem["asr_wav"]
        duration = pitem["duration"]
        cache_key = (case_idx, target_id)

        if cache_key in asr_cache:
            res = asr_cache[cache_key]
        else:
            settings = StudioSettings(engine=target_id, audio_enhancement=audio_enhancement)
            try:
                engine = REGISTRY.get_engine(settings)
                res = engine.transcribe(asr_wav, language=case.language, beam_size=settings.beam_size)
                asr_cache[cache_key] = res
            except Exception as exc:
                report_items.append(
                    {
                        "_order": (case_idx, eng_idx),
                        "case_id": case.id,
                        "category": case.category,
                        "requested_engine": eng_id,
                        "engine": target_id,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue

        repaired_words, align_rep = validate_and_repair_word_timings(
            res.words,
            audio_duration=duration,
            alignment_method=res.alignment_method,
            language=res.language,
        )
        raw_joined = " ".join(w.text for w in repaired_words)
        raw_metrics_native = evaluate_transcript(case.reference_text, raw_joined, to_roman=False)
        raw_metrics_roman = evaluate_transcript(case.reference_roman or case.reference_text, raw_joined, to_roman=True)
        staged.append(
            {
                "_order": (case_idx, eng_idx),
                "pitem": pitem,
                "eng_id": eng_id,
                "target_id": target_id,
                "res": res,
                "words": repaired_words,
                "align_rep": align_rep,
                "fa_method": res.alignment_method,
                "raw_joined": raw_joined,
                "raw_metrics_native": raw_metrics_native,
                "raw_metrics_roman": raw_metrics_roman,
            }
        )

    REGISTRY.unload_all()
    gc.collect()

    if enable_forced_alignment:
        for rec in staged:
            words = rec["words"]
            if any(w.source in ("ctc_frame", "segment_unaligned") for w in words):
                res = rec["res"]
                case = rec["pitem"]["case"]
                duration = rec["pitem"]["duration"]
                aligned_words, fa_method, _ = align_words_acoustically(
                    rec["pitem"]["asr_wav"], words, language=res.language or case.language
                )
                aligned_words, align_rep = validate_and_repair_word_timings(
                    aligned_words, audio_duration=duration, alignment_method=fa_method, language=res.language
                )
                rec["words"] = aligned_words
                rec["align_rep"] = align_rep
                rec["fa_method"] = fa_method
        unload_mms_aligner()
        gc.collect()

    for rec in staged:
        res = rec["res"]
        case = rec["pitem"]["case"]
        punct_words, punct_rep = restore_punctuation_on_words(
            rec["words"], language=res.language or case.language, enabled=enable_punctuation
        )
        punct_joined = " ".join(w.text for w in punct_words)
        rec["punct_rep"] = punct_rep
        rec["punct_metrics_native"] = evaluate_transcript(case.reference_text, punct_joined, to_roman=False)

        eff_script = resolve_script_mode(case.script_mode, res.language or case.language)
        script_words = apply_script_and_correction(
            punct_words, script_mode=eff_script, language=res.language or case.language
        )
        final_joined = " ".join(w.text for w in script_words)
        rec["script_words"] = script_words
        rec["final_joined"] = final_joined
        rec["final_metrics_native"] = evaluate_transcript(case.reference_text, final_joined, to_roman=False)
        rec["final_metrics_roman"] = evaluate_transcript(
            case.reference_roman or case.reference_text, final_joined, to_roman=True
        )
    unload_punctuation_model()
    gc.collect()

    staged.sort(key=lambda r: (str(r["res"].language or r["pitem"]["case"].language), r["_order"]))
    for rec in staged:
        res = rec["res"]
        case = rec["pitem"]["case"]
        duration = rec["pitem"]["duration"]
        script_words = rec["script_words"]
        cues, seg_method = segment_words_into_cues_with_info(
            script_words,
            SegmentationConfig(max_words_per_line=4),
            audio_duration=duration,
            language=res.language or case.language,
        )
        coverage = round(min(1.0, (max(w.end for w in script_words) / duration) if (script_words and duration) else 0.0), 4)
        max_cue_words = max((len(c.words) for c in cues), default=0)

        report_items.append(
            {
                "_order": rec["_order"],
                "case_id": case.id,
                "category": case.category,
                "requested_engine": rec["eng_id"],
                "engine": rec["target_id"],
                "model_name": res.model_name,
                "device": res.device,
                "provider": (res.metadata or {}).get("onnx_provider") or res.device,
                "compute_type": res.compute_type,
                "status": "ok",
                "audio_duration_sec": round(duration, 3),
                "audio_enhancement": rec["pitem"]["enh_strategy"],
                "audio_quality": rec["pitem"]["quality_report"].to_dict(),
                "model_load_sec": round(res.model_load_sec, 3),
                "transcribe_sec": round(res.transcribe_sec, 3),
                "rtf": round(res.transcribe_sec / duration, 3) if duration else None,
                "alignment_method": rec["fa_method"],
                "punctuation_applied": rec["punct_rep"].applied,
                "segmentation_method": seg_method,
                "cue_count": len(cues),
                "max_cue_words": max_cue_words,
                "audio_coverage_ratio": coverage,
                "timing_health": word_timing_health(script_words),
                "raw_metrics_native": rec["raw_metrics_native"].to_dict(),
                "raw_metrics_roman_normalized": rec["raw_metrics_roman"].to_dict(),
                "punctuated_metrics_native": rec["punct_metrics_native"].to_dict(),
                "final_metrics_native": rec["final_metrics_native"].to_dict(),
                "final_metrics_roman_normalized": rec["final_metrics_roman"].to_dict(),
                "raw_hypothesis": rec["raw_joined"],
                "final_hypothesis": rec["final_joined"],
            }
        )
    unload_stanza_pipelines()
    gc.collect()

    report_items.sort(key=lambda it: it.get("_order", (999, 999)))
    clean_items = [{k: v for k, v in it.items() if k != "_order"} for it in report_items]

    summary = {
        "engines_tested": engines,
        "missing_required_audio": missing_required,
        "results": clean_items,
    }
    target = out_path or (EXPORTS_DIR / "eval_report.json")
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_evaluation(
    engines: list[str],
    suite_path: Path | None = None,
    audio_enhancement: str = "auto",
    enable_punctuation: bool = True,
    enable_forced_alignment: bool = True,
    isolate_subprocesses: bool = True,
) -> dict[str, Any]:
    cases = load_eval_suite(suite_path) if suite_path else load_eval_suite()
    real_cases = [c for c in cases if c.audio_path and c.resolved_audio_path() and c.resolved_audio_path().exists()]

    distinct_targets: list[str] = []
    for c in real_cases:
        for eng_id in engines:
            tid = resolve_primary_engine_id(eng_id, c.language)
            if tid not in distinct_targets:
                distinct_targets.append(tid)

    # Isolate each distinct native runtime (CTranslate2, ONNX Runtime CUDA, Apex) in its own OS process
    # when multiple engines are benchmarked, preventing C++ heap/commit fragmentation on 16GB hosts.
    if not isolate_subprocesses or len(distinct_targets) <= 1 or not real_cases:
        return _run_evaluation_inprocess(
            engines,
            suite_path=suite_path,
            audio_enhancement=audio_enhancement,
            enable_punctuation=enable_punctuation,
            enable_forced_alignment=enable_forced_alignment,
        )

    per_target_results: dict[str, dict[str, Any]] = {}
    template_or_missing: dict[str, dict[str, Any]] = {}
    missing_required = 0

    with tempfile.TemporaryDirectory(prefix="eval_isolated_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for tid in distinct_targets:
            sub_out = tmp_path / f"{tid}.json"
            cmd = [
                sys.executable,
                "-m",
                "eval.runner",
                "--engines",
                tid,
                "--enhancement",
                audio_enhancement,
                "--in-process",
                "--out",
                str(sub_out),
            ]
            if suite_path:
                cmd.extend(["--suite", str(suite_path)])
            if not enable_punctuation:
                cmd.append("--no-punctuation")
            if not enable_forced_alignment:
                cmd.append("--no-forced-alignment")
            proc = subprocess.run(cmd, cwd=str(ROOT), text=True)
            if sub_out.exists():
                sub_rep = json.loads(sub_out.read_text(encoding="utf-8"))
                missing_required = max(missing_required, int(sub_rep.get("missing_required_audio", 0)))
                for item in sub_rep.get("results", []):
                    cid = item["case_id"]
                    if item.get("status") in ("template_no_audio", "failed_prerequisite"):
                        template_or_missing[cid] = item
                    else:
                        per_target_results[(cid, tid)] = item
            elif proc.returncode != 0:
                raise RuntimeError(f"Isolated eval subprocess failed for engine '{tid}' (exit={proc.returncode})")

    merged_results: list[dict[str, Any]] = []
    for case in cases:
        if case.id in template_or_missing:
            merged_results.append(template_or_missing[case.id])
            continue
        for eng_id in engines:
            tid = resolve_primary_engine_id(eng_id, case.language)
            rec = per_target_results.get((case.id, tid))
            if rec is not None:
                cloned = dict(rec)
                cloned["requested_engine"] = eng_id
                merged_results.append(cloned)
            else:
                merged_results.append(
                    {
                        "case_id": case.id,
                        "category": case.category,
                        "requested_engine": eng_id,
                        "engine": tid,
                        "status": "error",
                        "error": f"No subprocess output produced for ({case.id}, {tid})",
                    }
                )

    summary = {
        "engines_tested": engines,
        "missing_required_audio": missing_required,
        "results": merged_results,
    }
    out_path = EXPORTS_DIR / "eval_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Subtitle Studio ASR accuracy & speed evaluator")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["auto_route", "whisper", "indic_conformer", "hinglish_apex"],
        help="Engines to evaluate",
    )
    parser.add_argument("--suite", type=Path, default=None, help="Path to evaluation suite JSON")
    parser.add_argument("--enhancement", default="auto", choices=["off", "auto", "enhance"])
    parser.add_argument("--in-process", action="store_true", help="Run all engines in the current process")
    parser.add_argument("--no-punctuation", action="store_true", help="Disable punctuation restoration")
    parser.add_argument("--no-forced-alignment", action="store_true", help="Disable MMS_FA alignment")
    parser.add_argument("--out", type=Path, default=None, help="Optional custom output JSON path")
    args = parser.parse_args()

    if args.in_process or args.out is not None:
        report = _run_evaluation_inprocess(
            args.engines,
            suite_path=args.suite,
            audio_enhancement=args.enhancement,
            enable_punctuation=not args.no_punctuation,
            enable_forced_alignment=not args.no_forced_alignment,
            out_path=args.out,
        )
    else:
        report = run_evaluation(
            args.engines,
            suite_path=args.suite,
            audio_enhancement=args.enhancement,
            enable_punctuation=not args.no_punctuation,
            enable_forced_alignment=not args.no_forced_alignment,
            isolate_subprocesses=True,
        )

    for item in report["results"]:
        if item["status"] != "ok":
            print(f"[{item['case_id']}] ({item.get('engine', '-')}) -> {item['status']}: {item.get('notes') or item.get('error')}", flush=True)
            continue
        raw_n = item["raw_metrics_native"]
        raw_r = item["raw_metrics_roman_normalized"]
        fin_r = item["final_metrics_roman_normalized"]
        print(
            f"[{item['case_id']}] {item['engine']} ({item['device']}/{item['provider']}) | "
            f"transcribe={item['transcribe_sec']}s (RTF={item['rtf']}) | cov={item['audio_coverage_ratio']:.2f} | "
            f"Raw Native WER={raw_n['wer']:.3f} CER={raw_n['cer']:.3f} | "
            f"Raw->Final Roman WER={raw_r['wer']:.3f}->{fin_r['wer']:.3f} CER={raw_r['cer']:.3f}->{fin_r['cer']:.3f}",
            flush=True,
        )
    if report["missing_required_audio"] > 0:
        raise SystemExit(f"{report['missing_required_audio']} required audio prerequisite(s) missing")


if __name__ == "__main__":
    main()
