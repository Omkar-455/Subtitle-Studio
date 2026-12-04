from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

# Ensure Windows CUDA DLLs and FFmpeg PATH are configured when run directly as CLI
from app.config import EXPORTS_DIR, ROOT, StudioSettings, configure_cuda_dll_paths

configure_cuda_dll_paths()

from app.models.base import TranscriptionResult, WordTiming
from app.models.registry import REGISTRY, resolve_primary_engine_id
from app.services.alignment import align_words_acoustically, unload_mms_aligner, validate_and_repair_word_timings
from app.services.audio import enhance_audio_wav, extract_mono_wav
from app.services.comparison import compare_and_merge_candidates
from app.services.diagnostics import query_gpu_telemetry, query_system_hardware
from app.services.punctuation import restore_punctuation_on_words, unload_punctuation_model
from app.services.script_processor import apply_script_and_correction, resolve_script_mode
from app.services.segmentation import SegmentationConfig, segment_words_into_cues_with_info, unload_stanza_pipelines
from eval.dataset import load_eval_suite
from eval.metrics import (
    evaluate_cue_and_meaning_checks,
    evaluate_mixed_script_spans,
    evaluate_phrase_boundary_f1,
    evaluate_transcript,
    evaluate_word_timing_accuracy,
    word_timing_health,
)


def _peak_ram_vram_snapshot(prev_ram: float = 0.0, prev_vram: int = 0) -> tuple[float, int]:
    hw = query_system_hardware()
    gpu = query_gpu_telemetry()
    ram = float(hw.get("process_peak_ws_mb") or 0.0)
    vram = int(gpu.get("memory_used_mb") or 0) if isinstance(gpu, dict) else 0
    return max(prev_ram, ram), max(prev_vram, vram)


def _effective_eval_target(eng_id: str, case: Any) -> str:
    cat = (getattr(case, "category", "") or "").lower()
    lang = (getattr(case, "language", "") or "").lower()
    if eng_id in ("compare", "mixed_fusion"):
        return "mixed_fusion"
    if eng_id == "auto_route" and (cat in ("marathi_english", "hindi_english") or lang in ("marathi_english", "hindi_english")):
        return "mixed_fusion"
    return resolve_primary_engine_id(eng_id, lang)


def _aggregate_corpus_summary(clean_items: list[dict[str, Any]]) -> dict[str, Any]:
    by_engine: dict[str, dict[str, Any]] = {}
    not_tested: list[dict[str, Any]] = []
    for it in clean_items:
        status = it.get("status")
        if status == "template_no_audio":
            not_tested.append({"case_id": it.get("case_id"), "category": it.get("category"), "status": "NOT_TESTED", "notes": it.get("notes")})
            continue
        if status != "ok":
            continue
        key = str(it.get("requested_engine") or it.get("engine") or "unknown")
        grp = by_engine.setdefault(
            key,
            {
                "cases": 0,
                "total_duration_sec": 0.0,
                "total_transcribe_sec": 0.0,
                "total_end_to_end_sec": 0.0,
                "nat_sdi": 0,
                "nat_ref": 0,
                "rom_sdi": 0,
                "rom_ref": 0,
                "en_ref_tokens": 0,
                "en_preserved_hits": 0,
                "false_latin_on_indic": 0,
                "phrase_tp": 0,
                "phrase_fp": 0,
                "phrase_fn": 0,
                "max_peak_ram_mb": 0.0,
                "max_peak_vram_mb": 0,
            },
        )
        nat = it.get("final_metrics_native", {})
        rom = it.get("final_metrics_roman_normalized", {})
        mix = it.get("mixed_script_metrics", {})
        pb = it.get("phrase_boundary_metrics", {})
        grp["cases"] += 1
        grp["total_duration_sec"] += float(it.get("audio_duration_sec") or 0.0)
        grp["total_transcribe_sec"] += float(it.get("transcribe_sec") or 0.0)
        grp["total_end_to_end_sec"] += float(it.get("end_to_end_sec") or 0.0)
        grp["nat_sdi"] += int(nat.get("substitutions", 0)) + int(nat.get("deletions", 0)) + int(nat.get("insertions", 0))
        grp["nat_ref"] += int(nat.get("ref_words", 0))
        grp["rom_sdi"] += int(rom.get("substitutions", 0)) + int(rom.get("deletions", 0)) + int(rom.get("insertions", 0))
        grp["rom_ref"] += int(rom.get("ref_words", 0))
        grp["en_ref_tokens"] += int(mix.get("ref_english_tokens") or 0)
        grp["en_preserved_hits"] += int(mix.get("english_preserved_hits") or 0)
        grp["false_latin_on_indic"] += int(mix.get("false_latin_on_indic") or 0)
        grp["phrase_tp"] += int(pb.get("tp") or 0)
        grp["phrase_fp"] += int(pb.get("fp") or 0)
        grp["phrase_fn"] += int(pb.get("fn") or 0)
        grp["max_peak_ram_mb"] = max(grp["max_peak_ram_mb"], float(it.get("peak_ram_mb") or 0.0))
        grp["max_peak_vram_mb"] = max(grp["max_peak_vram_mb"], int(it.get("peak_vram_mb") or 0))

    summary_engines: dict[str, Any] = {}
    for key, g in by_engine.items():
        nat_wer = (g["nat_sdi"] / g["nat_ref"]) if g["nat_ref"] else None
        rom_wer = (g["rom_sdi"] / g["rom_ref"]) if g["rom_ref"] else None
        dur = g["total_duration_sec"]
        p_denom = g["phrase_tp"] + g["phrase_fp"]
        r_denom = g["phrase_tp"] + g["phrase_fn"]
        pb_prec = (g["phrase_tp"] / p_denom) if p_denom else None
        pb_rec = (g["phrase_tp"] / r_denom) if r_denom else None
        pb_f1 = ((2 * pb_prec * pb_rec) / (pb_prec + pb_rec)) if (pb_prec and pb_rec) else (0.0 if (pb_prec is not None and pb_rec is not None) else None)
        summary_engines[key] = {
            "cases_tested": g["cases"],
            "corpus_native_wer": round(nat_wer, 4) if nat_wer is not None else None,
            "corpus_native_word_match_score": round(max(0.0, 100.0 - nat_wer * 100.0), 2) if nat_wer is not None else None,
            "corpus_roman_wer": round(rom_wer, 4) if rom_wer is not None else None,
            "corpus_roman_word_match_score": round(max(0.0, 100.0 - rom_wer * 100.0), 2) if rom_wer is not None else None,
            "english_ref_tokens": g["en_ref_tokens"],
            "english_preserved_hits": g["en_preserved_hits"],
            "english_preservation_rate": round(g["en_preserved_hits"] / g["en_ref_tokens"], 4) if g["en_ref_tokens"] else None,
            "false_latin_on_indic_count": g["false_latin_on_indic"],
            "phrase_boundary_precision": round(pb_prec, 4) if pb_prec is not None else None,
            "phrase_boundary_recall": round(pb_rec, 4) if pb_rec is not None else None,
            "phrase_boundary_f1": round(pb_f1, 4) if pb_f1 is not None else None,
            "timing_validation_status": "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS",
            "total_duration_sec": round(dur, 2),
            "total_transcribe_sec": round(g["total_transcribe_sec"], 2),
            "total_end_to_end_sec": round(g["total_end_to_end_sec"], 2),
            "mean_asr_rtf": round(g["total_transcribe_sec"] / dur, 3) if dur else None,
            "mean_end_to_end_rtf": round(g["total_end_to_end_sec"] / dur, 3) if dur else None,
            "peak_ram_mb": round(g["max_peak_ram_mb"], 1),
            "peak_vram_mb": g["max_peak_vram_mb"],
        }
    return {
        "by_engine": summary_engines,
        "untested_categories": not_tested,
    }


def _run_mixed_fusion_for_case(
    case: Any,
    asr_wav: Path,
    duration: float,
    settings: StudioSettings,
) -> tuple[TranscriptionResult, list[WordTiming], float, dict[str, Any]]:
    """Execute the production multi-model fusion + validator pass cleanly for an evaluation clip."""
    lang_low = (case.language or "").lower()
    cat_low = (case.category or "").lower()
    if lang_low in ("hinglish",) or cat_low == "hinglish":
        eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "hinglish_apex"}))
        res = eng.transcribe(asr_wav, language="hinglish", script_mode="hinglish", beam_size=settings.beam_size)
        return res, res.words, 0.0, {"fusion_mode": "hinglish_apex", "transfers": 0}

    if lang_low in ("marathi", "marathi_english") or cat_low in ("marathi", "marathi_english"):
        ind_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "indic_conformer"}))
        ind_res = ind_eng.transcribe(asr_wav, language="marathi", script_mode=case.script_mode)
        ind_words, _ = validate_and_repair_word_timings(
            ind_res.words, audio_duration=duration, alignment_method=ind_res.alignment_method, language="mr"
        )
        REGISTRY.unload_all()
        gc.collect()

        whi_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "whisper"}))
        wh_res = whi_eng.transcribe(asr_wav, language="auto", script_mode=case.script_mode, beam_size=settings.beam_size)
        wh_words, _ = validate_and_repair_word_timings(
            wh_res.words, audio_duration=duration, alignment_method=wh_res.alignment_method, language="mr"
        )
        t_val = time.perf_counter()
        val_words = whi_eng.transcribe_english_validator(asr_wav) if hasattr(whi_eng, "transcribe_english_validator") else []
        val_sec = time.perf_counter() - t_val

        comp = compare_and_merge_candidates(
            ind_words,
            wh_words,
            secondary_is_all_roman=False,
            adopt_secondary_latin=True,
            english_validator_words=val_words or None,
            primary_language="mr",
            primary_model_name="indic_conformer",
            secondary_model_name="whisper",
            validator_model_name="whisper_en_validator",
        )
        fused = TranscriptionResult(
            engine="mixed_fusion",
            model_name=f"{ind_res.model_name} + {wh_res.model_name}",
            device=ind_res.device,
            compute_type=f"{ind_res.compute_type}+{wh_res.compute_type}",
            language="mr",
            language_probability=1.0,
            duration=duration,
            raw_text=" ".join(w.text for w in comp.merged_words),
            segments=ind_res.segments,
            words=comp.merged_words,
            alignment_method=f"{ind_res.alignment_method}+cross_model",
            alignment_limitations=list(ind_res.alignment_limitations),
            model_load_sec=ind_res.model_load_sec + wh_res.model_load_sec,
            transcribe_sec=ind_res.transcribe_sec + wh_res.transcribe_sec + val_sec,
            metadata={"onnx_provider": (ind_res.metadata or {}).get("onnx_provider")},
        )
        return fused, comp.merged_words, val_sec, {"fusion_mode": "marathi_english_triangulation", "transfers": comp.secondary_evidence_count}

    # Hindi / Hindi+English mixed fusion
    whi_eng = REGISTRY.get_engine(settings.model_copy(update={"engine": "whisper"}))
    wh_res = whi_eng.transcribe(asr_wav, language="hindi", script_mode=case.script_mode, beam_size=settings.beam_size)
    wh_words, _ = validate_and_repair_word_timings(
        wh_res.words, audio_duration=duration, alignment_method=wh_res.alignment_method, language="hi"
    )
    t_val = time.perf_counter()
    val_words = whi_eng.transcribe_english_validator(asr_wav) if hasattr(whi_eng, "transcribe_english_validator") else []
    val_sec = time.perf_counter() - t_val
    comp = compare_and_merge_candidates(
        wh_words,
        [],
        secondary_is_all_roman=False,
        adopt_secondary_latin=True,
        english_validator_words=val_words or None,
        primary_language="hi",
        primary_model_name="whisper",
        validator_model_name="whisper_en_validator",
    )
    fused = TranscriptionResult(
        engine="mixed_fusion",
        model_name=f"{wh_res.model_name} (hi+en_val)",
        device=wh_res.device,
        compute_type=wh_res.compute_type,
        language="hi",
        language_probability=wh_res.language_probability,
        duration=duration,
        raw_text=" ".join(w.text for w in comp.merged_words),
        segments=wh_res.segments,
        words=comp.merged_words,
        alignment_method=wh_res.alignment_method,
        alignment_limitations=list(wh_res.alignment_limitations),
        model_load_sec=wh_res.model_load_sec,
        transcribe_sec=wh_res.transcribe_sec + val_sec,
        metadata=wh_res.metadata,
    )
    return fused, comp.merged_words, val_sec, {"fusion_mode": "hindi_english_validated", "transfers": comp.secondary_evidence_count}


def _run_evaluation_inprocess(
    engines: list[str],
    suite_path: Path | None = None,
    audio_enhancement: str = "auto",
    enable_punctuation: bool = True,
    enable_forced_alignment: bool = True,
    out_path: Path | None = None,
    beam_size: int | None = None,
    device: str = "auto",
    compute_type: str = "auto",
    performance_profile: str = "best_quality",
    case_ids: list[str] | None = None,
) -> dict[str, Any]:
    cases = load_eval_suite(suite_path) if suite_path else load_eval_suite()
    if case_ids:
        wanted = set(case_ids)
        cases = [c for c in cases if c.id in wanted]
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

        t_prep = time.perf_counter()
        raw_wav, duration, _ = extract_mono_wav(audio_file, use_cache=True)
        asr_wav, quality_report, enh_strategy = enhance_audio_wav(raw_wav, mode=audio_enhancement)
        prep_sec = time.perf_counter() - t_prep
        prepared_cases.append(
            {
                "case_idx": case_idx,
                "case": case,
                "asr_wav": asr_wav,
                "duration": duration,
                "prep_sec": prep_sec,
                "quality_report": quality_report,
                "enh_strategy": enh_strategy,
            }
        )

    # Phase 1: Run ASR grouped by target engine ID, then release ASR engines before loading downstream Torch/ONNX models
    tasks: list[tuple[int, int, dict[str, Any], str, str]] = []
    for pitem in prepared_cases:
        for eng_idx, eng_id in enumerate(engines):
            target_id = _effective_eval_target(eng_id, pitem["case"])
            tasks.append((pitem["case_idx"], eng_idx, pitem, eng_id, target_id))

    engine_priority = {"whisper": 0, "hinglish_apex": 1, "hinglish_ct2": 2, "indic_conformer": 3, "mixed_fusion": 4}
    tasks.sort(key=lambda t: (engine_priority.get(t[4], 9), t[4], t[0], t[1]))

    staged: list[dict[str, Any]] = []
    asr_cache: dict[tuple[int, str], tuple[TranscriptionResult, list[WordTiming], float, dict[str, Any]]] = {}
    eff_beam = beam_size if beam_size is not None else StudioSettings().beam_size
    peak_ram, peak_vram = _peak_ram_vram_snapshot()

    for case_idx, eng_idx, pitem, eng_id, target_id in tasks:
        case = pitem["case"]
        asr_wav = pitem["asr_wav"]
        duration = pitem["duration"]
        cache_key = (case_idx, target_id)

        if cache_key in asr_cache:
            res, fused_words, val_sec, fusion_meta = asr_cache[cache_key]
        else:
            settings = StudioSettings(
                engine=target_id,
                audio_enhancement=audio_enhancement,
                beam_size=eff_beam,
                device=device,
                compute_type=compute_type,
                performance_profile=performance_profile,
            )
            try:
                if target_id == "mixed_fusion":
                    res, fused_words, val_sec, fusion_meta = _run_mixed_fusion_for_case(case, asr_wav, duration, settings)
                else:
                    engine = REGISTRY.get_engine(settings)
                    res = engine.transcribe(asr_wav, language=case.language, beam_size=settings.beam_size)
                    fused_words = res.words
                    val_sec = 0.0
                    fusion_meta = {"fusion_mode": "single_engine", "transfers": 0}
                asr_cache[cache_key] = (res, fused_words, val_sec, fusion_meta)
                peak_ram, peak_vram = _peak_ram_vram_snapshot(peak_ram, peak_vram)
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
            fused_words,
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
                "fa_sec": 0.0,
                "fa_failures": 0,
                "val_sec": val_sec,
                "fusion_meta": fusion_meta,
                "raw_joined": raw_joined,
                "raw_metrics_native": raw_metrics_native,
                "raw_metrics_roman": raw_metrics_roman,
            }
        )

    REGISTRY.unload_all()
    gc.collect()

    # Phase 2: Forced alignment (MMS_FA), then release Torch MMS_FA weights cleanly
    if enable_forced_alignment:
        try:
            for rec in staged:
                words = rec["words"]
                if any(w.is_estimated or w.source in ("segment_unaligned", "estimated_segment_only") for w in words):
                    res = rec["res"]
                    case = rec["pitem"]["case"]
                    duration = rec["pitem"]["duration"]
                    t_fa = time.perf_counter()
                    aligned_words, fa_method, _ = align_words_acoustically(
                        rec["pitem"]["asr_wav"], words, language=res.language or case.language
                    )
                    aligned_words, align_rep = validate_and_repair_word_timings(
                        aligned_words, audio_duration=duration, alignment_method=fa_method, language=res.language
                    )
                    rec["fa_sec"] = time.perf_counter() - t_fa
                    if fa_method == "fallback_original":
                        rec["fa_failures"] += 1
                    rec["words"] = aligned_words
                    rec["align_rep"] = align_rep
                    rec["fa_method"] = fa_method
                    peak_ram, peak_vram = _peak_ram_vram_snapshot(peak_ram, peak_vram)
        finally:
            unload_mms_aligner()
            gc.collect()

    # Phase 3: Local Word-Invariant Punctuation (pcs_47lang) + Script Normalization, then release ONNX punctuator
    for rec in staged:
        res = rec["res"]
        case = rec["pitem"]["case"]
        t_ps = time.perf_counter()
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
        rec["post_asr_sec"] = time.perf_counter() - t_ps
        final_joined = " ".join(w.text for w in script_words)
        rec["script_words"] = script_words
        rec["final_joined"] = final_joined
        rec["final_metrics_native"] = evaluate_transcript(case.reference_text, final_joined, to_roman=False)
        rec["final_metrics_roman"] = evaluate_transcript(
            case.reference_roman or case.reference_text, final_joined, to_roman=True
        )
    unload_punctuation_model()
    gc.collect()

    # Phase 4: Syntactic Segmentation grouped by language to keep Stanza single-resident
    staged.sort(key=lambda r: (str(r["res"].language or r["pitem"]["case"].language), r["_order"]))
    for rec in staged:
        res = rec["res"]
        case = rec["pitem"]["case"]
        duration = rec["pitem"]["duration"]
        script_words = rec["script_words"]
        t_seg = time.perf_counter()
        cues, seg_method = segment_words_into_cues_with_info(
            script_words,
            SegmentationConfig(max_words_per_line=4),
            audio_duration=duration,
            language=res.language or case.language,
        )
        seg_sec = time.perf_counter() - t_seg
        cues_dicts = [c.to_dict() for c in cues]
        coverage = round(min(1.0, (max(w.end for w in script_words) / duration) if (script_words and duration) else 0.0), 4)
        max_cue_words = max((len(c.words) for c in cues), default=0)

        end_to_end_sec = round(
            rec["pitem"]["prep_sec"] + res.model_load_sec + res.transcribe_sec + rec["fa_sec"] + rec["post_asr_sec"] + seg_sec,
            3,
        )
        prov_counts: dict[str, int] = {}
        for w in script_words:
            prov_counts[w.review_status] = prov_counts.get(w.review_status, 0) + 1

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
                "beam_size": eff_beam,
                "status": "ok",
                "audio_duration_sec": round(duration, 3),
                "audio_enhancement": rec["pitem"]["enh_strategy"],
                "audio_quality": rec["pitem"]["quality_report"].to_dict(),
                "model_load_sec": round(res.model_load_sec, 3),
                "transcribe_sec": round(res.transcribe_sec, 3),
                "validator_sec": round(rec["val_sec"], 3),
                "alignment_sec": round(rec["fa_sec"], 3),
                "end_to_end_sec": end_to_end_sec,
                "rtf": round(res.transcribe_sec / duration, 3) if duration else None,
                "end_to_end_rtf": round(end_to_end_sec / duration, 3) if duration else None,
                "peak_ram_mb": round(peak_ram, 1),
                "peak_vram_mb": peak_vram,
                "alignment_method": rec["fa_method"],
                "alignment_failures": rec["fa_failures"],
                "punctuation_applied": rec["punct_rep"].applied,
                "segmentation_method": seg_method,
                "cue_count": len(cues),
                "max_cue_words": max_cue_words,
                "audio_coverage_ratio": coverage,
                "timing_health": word_timing_health(script_words),
                "timing_validation": evaluate_word_timing_accuracy(
                    script_words, getattr(case, "word_timestamps_gold", None)
                ),
                "provenance": {
                    "source": getattr(case, "source", "") or "internal_local_clip",
                    "license": getattr(case, "license", "") or "private_eval_fixture",
                    "annotator_status": getattr(case, "annotator_status", "") or "author_verified",
                },
                "fusion_info": rec["fusion_meta"],
                "word_review_status_counts": prov_counts,
                "mixed_script_metrics": evaluate_mixed_script_spans(case.reference_text, rec["final_joined"]),
                "phrase_boundary_metrics": evaluate_phrase_boundary_f1(
                    getattr(case, "phrase_boundaries", None) or case.reference_text,
                    cues_dicts,
                ),
                "cue_and_meaning_checks": evaluate_cue_and_meaning_checks(case.reference_text, rec["final_joined"], cues_dicts),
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
        "hardware": query_system_hardware(),
        "gpu": query_gpu_telemetry(),
        "corpus_summary": _aggregate_corpus_summary(clean_items),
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
    beam_size: int | None = None,
    device: str = "auto",
    compute_type: str = "auto",
    performance_profile: str = "best_quality",
) -> dict[str, Any]:
    cases = load_eval_suite(suite_path) if suite_path else load_eval_suite()
    real_cases = [c for c in cases if c.audio_path and c.resolved_audio_path() and c.resolved_audio_path().exists()]

    distinct_targets: list[str] = []
    for c in real_cases:
        for eng_id in engines:
            tid = _effective_eval_target(eng_id, c)
            if tid not in distinct_targets:
                distinct_targets.append(tid)

    # Isolate each distinct native runtime (CTranslate2, ONNX Runtime CUDA, Apex, mixed_fusion) in its own OS process
    # when multiple engines are benchmarked, preventing C++ heap/commit fragmentation on 16GB hosts.
    if not isolate_subprocesses or len(distinct_targets) <= 1 or not real_cases:
        return _run_evaluation_inprocess(
            engines,
            suite_path=suite_path,
            audio_enhancement=audio_enhancement,
            enable_punctuation=enable_punctuation,
            enable_forced_alignment=enable_forced_alignment,
            beam_size=beam_size,
            device=device,
            compute_type=compute_type,
            performance_profile=performance_profile,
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
                "--device",
                device,
                "--compute-type",
                compute_type,
                "--performance-profile",
                performance_profile,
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
            if beam_size is not None:
                cmd.extend(["--beam-size", str(beam_size)])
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
            tid = _effective_eval_target(eng_id, case)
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
        "hardware": query_system_hardware(),
        "gpu": query_gpu_telemetry(),
        "corpus_summary": _aggregate_corpus_summary(merged_results),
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
    parser.add_argument("--beam-size", type=int, default=None, help="Override beam size")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"], help="Device override for benchmark matrix")
    parser.add_argument("--compute-type", default="auto", help="Compute quantization type override (e.g. auto, int8, int8_float16, float16)")
    parser.add_argument("--performance-profile", default="best_quality", choices=["best_quality", "balanced", "compatibility"])
    parser.add_argument("--case-ids", nargs="*", default=None, help="Optional subset of case IDs to evaluate")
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
            beam_size=args.beam_size,
            device=args.device,
            compute_type=args.compute_type,
            performance_profile=args.performance_profile,
            case_ids=args.case_ids,
        )
    else:
        report = run_evaluation(
            args.engines,
            suite_path=args.suite,
            audio_enhancement=args.enhancement,
            enable_punctuation=not args.no_punctuation,
            enable_forced_alignment=not args.no_forced_alignment,
            isolate_subprocesses=True,
            beam_size=args.beam_size,
            device=args.device,
            compute_type=args.compute_type,
            performance_profile=args.performance_profile,
        )

    for item in report["results"]:
        if item["status"] != "ok":
            print(f"[{item['case_id']}] ({item.get('engine', '-')}) -> {item['status']}: {item.get('notes') or item.get('error')}", flush=True)
            continue
        raw_n = item["raw_metrics_native"]
        raw_r = item["raw_metrics_roman_normalized"]
        fin_n = item["final_metrics_native"]
        fin_r = item["final_metrics_roman_normalized"]
        mix = item.get("mixed_script_metrics", {})
        print(
            f"[{item['case_id']}] {item['requested_engine']}/{item['engine']} ({item['device']}/{item['provider']}) | "
            f"load={item['model_load_sec']}s asr={item['transcribe_sec']}s(RTF={item['rtf']}) e2e={item['end_to_end_sec']}s | "
            f"Match={fin_n['word_match_score']:.1f}% NativeWER={raw_n['wer']:.3f}->{fin_n['wer']:.3f} "
            f"RomanWER={raw_r['wer']:.3f}->{fin_r['wer']:.3f} EN_pres={mix.get('english_preservation_rate')}",
            flush=True,
        )
    if report["missing_required_audio"] > 0:
        raise SystemExit(f"{report['missing_required_audio']} required audio prerequisite(s) missing")


if __name__ == "__main__":
    main()
