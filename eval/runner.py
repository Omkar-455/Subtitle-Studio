from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure Windows CUDA DLLs and FFmpeg PATH are configured when run directly as CLI
if sys.platform == "win32":
    import site
    for pkg in site.getsitepackages():
        ct2_dir = Path(pkg) / "ctranslate2"
        if ct2_dir.is_dir():
            try:
                os.add_dll_directory(str(ct2_dir))
            except Exception:
                pass
            os.environ["PATH"] = f"{ct2_dir};{os.environ.get('PATH', '')}"

from app.config import EXPORTS_DIR, StudioSettings
from app.models.registry import REGISTRY
from app.services.alignment import validate_and_repair_word_timings
from app.services.audio import extract_mono_wav
from app.services.script_processor import apply_script_and_correction
from app.services.segmentation import SegmentationConfig, segment_words_into_cues
from eval.dataset import load_eval_suite
from eval.metrics import evaluate_transcript, word_timing_health


def run_evaluation(
    engines: list[str],
    suite_path: Path | None = None,
    use_correction: bool = True,
) -> dict[str, Any]:
    cases = load_eval_suite(suite_path) if suite_path else load_eval_suite()
    report_items: list[dict[str, Any]] = []

    for case in cases:
        audio_file = case.resolved_audio_path()
        if not audio_file or not audio_file.exists():
            report_items.append(
                {
                    "case_id": case.id,
                    "category": case.category,
                    "status": "skipped_no_audio",
                    "notes": case.notes,
                }
            )
            continue

        wav_path, duration, cache_hit = extract_mono_wav(audio_file, use_cache=True)
        for eng_id in engines:
            settings = StudioSettings(engine=eng_id, use_correction=use_correction)
            engine = REGISTRY.get_engine(settings)
            try:
                res = engine.transcribe(wav_path, language=case.language, beam_size=settings.beam_size)
            except Exception as exc:
                report_items.append(
                    {
                        "case_id": case.id,
                        "category": case.category,
                        "engine": eng_id,
                        "status": "error",
                        "error": str(exc),
                    }
                )
                continue

            repaired_words, _ = validate_and_repair_word_timings(
                res.words,
                audio_duration=duration,
                alignment_method=res.alignment_method,
                language=res.language,
            )

            # Evaluate RAW ASR output separately from SAFE-CORRECTED & ROMANIZED outputs
            raw_joined = " ".join(w.text for w in repaired_words)
            raw_metrics_native = evaluate_transcript(case.reference_text, raw_joined, to_roman=False)
            raw_metrics_roman = evaluate_transcript(
                case.reference_roman or case.reference_text, raw_joined, to_roman=True
            )

            corrected_words = apply_script_and_correction(
                repaired_words,
                script_mode="native",
                language=case.language,
                use_correction=True,
            )
            corr_joined = " ".join(w.text for w in corrected_words)
            corr_metrics_native = evaluate_transcript(case.reference_text, corr_joined, to_roman=False)
            corr_metrics_roman = evaluate_transcript(
                case.reference_roman or case.reference_text, corr_joined, to_roman=True
            )

            cues = segment_words_into_cues(
                corrected_words,
                SegmentationConfig(max_words_per_line=4),
                audio_duration=duration,
            )

            report_items.append(
                {
                    "case_id": case.id,
                    "category": case.category,
                    "engine": eng_id,
                    "model_name": res.model_name,
                    "device": res.device,
                    "compute_type": res.compute_type,
                    "status": "ok",
                    "audio_duration_sec": round(duration, 3),
                    "model_load_sec": round(res.model_load_sec, 3),
                    "transcribe_sec": round(res.transcribe_sec, 3),
                    "rtf": round(res.transcribe_sec / duration, 3) if duration else None,
                    "cue_count": len(cues),
                    "timing_health": word_timing_health(repaired_words),
                    "raw_metrics_native": raw_metrics_native.to_dict(),
                    "raw_metrics_roman_normalized": raw_metrics_roman.to_dict(),
                    "corrected_metrics_native": corr_metrics_native.to_dict(),
                    "corrected_metrics_roman_normalized": corr_metrics_roman.to_dict(),
                    "raw_hypothesis": raw_joined,
                    "corrected_hypothesis": corr_joined,
                }
            )

    summary = {"engines_tested": engines, "results": report_items}
    out_path = EXPORTS_DIR / "eval_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Subtitle Studio ASR accuracy & speed evaluator")
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["whisper", "indic_conformer", "hinglish_ct2"],
        help="Engines to evaluate",
    )
    parser.add_argument("--suite", type=Path, default=None, help="Path to evaluation suite JSON")
    args = parser.parse_args()
    report = run_evaluation(args.engines, suite_path=args.suite)
    for item in report["results"]:
        if item["status"] != "ok":
            print(f"[{item['case_id']}] ({item.get('engine', '-')}) -> {item['status']}: {item.get('notes') or item.get('error')}")
            continue
        raw_r = item["raw_metrics_roman_normalized"]
        cor_r = item["corrected_metrics_roman_normalized"]
        raw_n = item["raw_metrics_native"]
        print(
            f"[{item['case_id']}] {item['engine']} | dur={item['audio_duration_sec']}s "
            f"transcribe={item['transcribe_sec']}s (RTF={item['rtf']}) | "
            f"Native WER={raw_n['wer']:.3f} CER={raw_n['cer']:.3f} | "
            f"Phonetic/Roman WER={raw_r['wer']:.3f}->{cor_r['wer']:.3f} CER={raw_r['cer']:.3f}->{cor_r['cer']:.3f}"
        )


if __name__ == "__main__":
    main()
