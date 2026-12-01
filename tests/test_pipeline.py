from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.config as app_config
import app.main as app_main
import app.services.segmentation as seg_service
import eval.runner as eval_runner
from app.models.base import WordTiming
from app.models.indic_conformer import ctc_tokens_to_words
from app.models.registry import resolve_primary_engine_id
from app.services.alignment import validate_and_repair_word_timings
from app.services.audio import analyze_audio_quality, deduplicate_overlap_words, enhance_audio_wav
from app.services.comparison import compare_and_merge_candidates
from app.services.exporter import make_ass, make_srt, make_vtt
from app.services.punctuation import restore_punctuation_on_words
from app.services.script_processor import (
    apply_script_and_correction,
    contains_devanagari,
    devanagari_word_to_roman,
    resolve_script_mode,
)
from app.services.segmentation import SegmentationConfig, segment_words_into_cues_with_info
from eval.metrics import (
    evaluate_cue_and_meaning_checks,
    evaluate_mixed_script_spans,
    evaluate_transcript,
    word_timing_health,
)
from app.services.diagnostics import query_system_hardware
from eval.runner import run_evaluation


def _make_words(sentence: str, step: float = 0.28) -> list[WordTiming]:
    toks = sentence.split()
    return [
        WordTiming(start=round(i * step, 3), end=round(i * step + step - 0.02, 3), text=tok)
        for i, tok in enumerate(toks)
    ]


def _write_pcm_wav(path: Path, samples: np.ndarray, sr: int = 16000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_word_alignment_repairs_and_logs_corrections():
    words = [
        WordTiming(start=0.0, end=0.0, text="मित्रांनो,", source="whisper"),  # zero duration
        WordTiming(start=0.5, end=1.2, text="आज", source="whisper"),
        WordTiming(start=1.1, end=1.5, text="आपण", source="whisper"),  # overlap
        WordTiming(start=2.0, end=7.5, text="त", source="ctc_frame"),  # anomalous tail
    ]
    repaired, report = validate_and_repair_word_timings(words, audio_duration=8.0, language="mr")
    assert report.zero_duration_fixed >= 1
    assert report.overlaps_fixed >= 1
    assert report.anomalous_tails_capped >= 1
    assert len(report.corrections) >= 3
    health = word_timing_health(repaired)
    assert health["overlaps"] == 0
    assert health["zero_durations"] == 0
    assert repaired[-1].end < 3.5

    # Honest reporting of unaligned segment-only words (no fake timing claims)
    unaligned = [
        WordTiming(start=0.0, end=1.0, text="hello", source="segment_unaligned", is_estimated=True),
        WordTiming(start=0.0, end=1.0, text="world", source="segment_unaligned", is_estimated=True),
    ]
    _, rep_u = validate_and_repair_word_timings(unaligned, audio_duration=1.5, alignment_method="segment_unaligned", language="en")
    assert rep_u.estimated_word_count == 2
    assert rep_u.limitations


def test_ctc_tokens_to_words_preserves_frame_spans():
    tokens = ["▁हे", "▁sun", "sc", "reen", "▁आहे।"]
    starts = [0.08, 0.36, 0.52, 0.64, 0.96]
    ends = [0.24, 0.52, 0.64, 0.88, 1.16]
    words = ctc_tokens_to_words(
        tokens,
        starts,
        offset_sec=10.0,
        chunk_duration=2.0,
        token_end_timestamps=ends,
    )
    assert [w.text for w in words] == ["हे", "sunscreen", "आहे।"]
    assert all(w.source == "ctc_frame" for w in words)
    assert words[0].start == 10.08
    assert words[0].end == 10.24
    assert words[1].start == 10.36
    assert words[1].end == 10.88


def test_language_routing_and_explicit_override():
    assert resolve_primary_engine_id("auto_route", "marathi") == "indic_conformer"
    assert resolve_primary_engine_id("auto_route", "hindi") == "whisper"
    assert resolve_primary_engine_id("auto_route", "english") == "whisper"
    assert resolve_primary_engine_id("auto_route", "hinglish") == "hinglish_apex"
    assert resolve_primary_engine_id("whisper", "marathi") == "whisper"
    assert resolve_primary_engine_id("indic_conformer", "hindi") == "indic_conformer"
    assert resolve_primary_engine_id("hinglish_apex", "english") == "hinglish_apex"


def test_audio_quality_enhancement_and_overlap_dedup(tmp_path: Path):
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    clean = np.zeros_like(t)
    clean[sr // 4 : (3 * sr) // 4] = 0.25 * np.sin(2 * np.pi * 220 * t[: sr // 2])
    clean[(5 * sr) // 4 : (7 * sr) // 4] = 0.22 * np.sin(2 * np.pi * 330 * t[: sr // 2])
    clean_wav = _write_pcm_wav(tmp_path / "clean.wav", clean, sr)
    rep_clean = analyze_audio_quality(clean_wav)
    assert rep_clean.recommended_enhancement == "none"

    quiet = clean * 0.1
    quiet_wav = _write_pcm_wav(tmp_path / "quiet.wav", quiet, sr)
    rep_quiet = analyze_audio_quality(quiet_wav)
    assert rep_quiet.is_quiet is True
    assert rep_quiet.recommended_enhancement == "loudnorm"

    rng = np.random.default_rng(42)
    noisy = clean * 0.2 + rng.normal(0, 0.03, size=clean.shape)
    noisy_wav = _write_pcm_wav(tmp_path / "noisy.wav", noisy, sr)
    rep_noisy = analyze_audio_quality(noisy_wav)
    assert rep_noisy.is_noisy is True
    assert rep_noisy.recommended_enhancement == "denoise_and_norm"

    raw_out, _, strat = enhance_audio_wav(noisy_wav, mode="off")
    assert raw_out == noisy_wav
    assert strat == "none"

    chunk1 = [
        WordTiming(start=14.0, end=14.4, text="हे"),
        WordTiming(start=14.45, end=14.85, text="तुमचं"),
        WordTiming(start=14.90, end=15.30, text="routine"),
    ]
    chunk2 = [
        WordTiming(start=14.92, end=15.32, text="routine"),
        WordTiming(start=15.40, end=15.80, text="आहे."),
    ]
    merged = deduplicate_overlap_words(chunk1, chunk2, boundary_sec=15.0, overlap_radius_sec=1.0)
    assert [w.text for w in merged] == ["हे", "तुमचं", "routine", "आहे."]


def test_evidence_based_comparison_without_hardcoded_dicts():
    indic = [
        WordTiming(start=0.10, end=0.45, text="तुमचं"),
        WordTiming(start=0.50, end=0.95, text="बेसिक"),
        WordTiming(start=1.00, end=1.45, text="स्किनकेअर"),
        WordTiming(start=1.50, end=1.90, text="आहे"),
    ]
    whisper_mixed = [
        WordTiming(start=0.12, end=0.48, text="तुमचं"),
        WordTiming(start=0.52, end=0.98, text="basic"),
        WordTiming(start=1.02, end=1.48, text="skincare"),
        WordTiming(start=1.52, end=1.92, text="आहे"),
    ]
    comp = compare_and_merge_candidates(
        indic,
        whisper_mixed,
        secondary_is_all_roman=False,
        adopt_secondary_latin=True,
    )
    assert [w.text for w in comp.merged_words] == ["तुमचं", "basic", "skincare", "आहे"]

    # When secondary candidate is all-Roman Hinglish, preserve native Devanagari backbone
    hinglish_roman = [
        WordTiming(start=0.12, end=0.48, text="tumcha"),
        WordTiming(start=0.52, end=0.98, text="basic"),
        WordTiming(start=1.02, end=1.48, text="skincare"),
        WordTiming(start=1.52, end=1.92, text="aahe"),
    ]
    comp_keep = compare_and_merge_candidates(
        indic,
        hinglish_roman,
        secondary_is_all_roman=True,
        adopt_secondary_latin=False,
    )
    assert [w.text for w in comp_keep.merged_words] == ["तुमचं", "बेसिक", "स्किनकेअर", "आहे"]


def test_pure_grapheme_transliteration_and_six_script_modes():
    assert devanagari_word_to_roman("बाळ", language="mr") == "baal"
    assert devanagari_word_to_roman("ज्ञान", language="mr") == "dnyaan"
    assert devanagari_word_to_roman("ज्ञान", language="hi") == "gyaan"
    assert devanagari_word_to_roman("करतो", language="mr") == "karto"
    assert devanagari_word_to_roman("कमल", language="hi") == "kamal"

    sample = _make_words("तुमचं basic skincare आहे।")
    mr_nat = apply_script_and_correction(sample, script_mode=resolve_script_mode("marathi_native", "mr"), language="mr")
    assert [w.text for w in mr_nat] == ["तुमचं", "basic", "skincare", "आहे।"]

    mr_rom = apply_script_and_correction(sample, script_mode="marathi_roman", language="mr")
    assert [w.text for w in mr_rom] == ["Tumcha", "basic", "skincare", "aahe."]

    hi_rom = apply_script_and_correction(_make_words("आपका basic computer science है।"), script_mode="hindi_roman", language="hi")
    assert [w.text for w in hi_rom] == ["Aapka", "basic", "computer", "science", "hai."]

    en_out = apply_script_and_correction(_make_words("Hello world today."), script_mode="english", language="en")
    assert [w.text for w in en_out] == ["Hello", "world", "today."]

    assert resolve_script_mode("roman_hinglish", "mr") == "marathi_roman"
    assert resolve_script_mode("roman_hinglish", "hi") == "hinglish"
    assert resolve_script_mode("hindi_native", "hi") == "hindi_native"
    assert resolve_script_mode("hindi_roman", "hi") == "hindi_roman"
    assert resolve_script_mode("hinglish", "hi") == "hinglish"

    # Mixed-language and mixed-script modes preserve genuine spoken English tokens cleanly
    mr_mix_in = _make_words("आज आपण एक important topic discuss करणार आहोत.")
    mr_mix = apply_script_and_correction(mr_mix_in, script_mode="marathi_english", language="marathi_english")
    assert [w.text for w in mr_mix] == ["आज", "आपण", "एक", "important", "topic", "discuss", "करणार", "आहोत."]

    mr_rom_mix = apply_script_and_correction(mr_mix_in, script_mode="marathi_roman_mixed", language="marathi_english")
    assert " ".join(w.text for w in mr_rom_mix) == "Aaj aapan ek important topic discuss karnaar aahot."

    hi_mix_in = _make_words("आज हम एक important topic discuss करने वाले हैं।")
    hi_mix = apply_script_and_correction(hi_mix_in, script_mode="hindi_english", language="hindi_english")
    assert [w.text for w in hi_mix] == ["आज", "हम", "एक", "important", "topic", "discuss", "करने", "वाले", "हैं।"]

    hi_rom_mix = apply_script_and_correction(hi_mix_in, script_mode="hinglish", language="hindi_english")
    assert " ".join(w.text for w in hi_rom_mix) == "Aaj ham ek important topic discuss karne vaale hain."

    assert resolve_script_mode("preserve_mixed", "mr") == "marathi_english"
    assert resolve_script_mode("preserve_mixed", "hi") == "hindi_english"
    assert resolve_script_mode("preserve_mixed", "en") == "english"
    assert resolve_script_mode("preserve_mixed", "hinglish") == "hinglish"
    assert resolve_primary_engine_id("auto_route", "marathi_english") == "indic_conformer"
    assert resolve_primary_engine_id("auto_route", "hindi_english") == "whisper"


def test_word_invariant_punctuation_restoration():
    words = _make_words("आज आपण एक important topic discuss करणार आहोत")
    bare_before = [w.text.rstrip(".,?!।;:") for w in words]

    out_disabled, rep_off = restore_punctuation_on_words(words, language="mr", enabled=False)
    assert rep_off.applied is False
    assert [w.text for w in out_disabled] == [w.text for w in words]

    out_enabled, _ = restore_punctuation_on_words(words, language="mr", enabled=True)
    assert len(out_enabled) == len(words)
    assert [w.text.rstrip(".,?!।;:") for w in out_enabled] == bare_before
    for a, b in zip(words, out_enabled):
        assert a.start == b.start
        assert a.end == b.end


def test_syntactic_segmentation_invariants_and_fallback(monkeypatch: pytest.MonkeyPatch):
    expressions = [
        ("mr", "Ma'am माझं तीन महिन्यावर लग्न आलं आहे"),
        ("mr", "आणि मला माझी skin चांगली करायची आहे"),
        ("mr", "face wash moisturizer आणि lot of amount of sunscreen"),
        ("hi", "aaj hum computer science aur peer pressure ke baare mein baat karenge"),
        ("en", "First we check your daily skincare routine carefully."),
    ]
    for lang, expr in expressions:
        words = _make_words(expr)
        cues, method = segment_words_into_cues_with_info(
            words,
            SegmentationConfig(max_words_per_line=4),
            audio_duration=len(words) * 0.3,
            language=lang,
        )
        assert method.startswith("stanza_ud_") or "prosody" in method
        assert all(1 <= len(c.words) <= 5 for c in cues), f"Exceeded 5w on {expr}: {cues}"
        assert " ".join(c.text for c in cues) == expr
        for idx, cue in enumerate(cues):
            d = cue.to_dict()
            assert len(d["words"]) == len(cue.words)
            assert cue.start == round(cue.words[0].start, 3)
            assert cue.end == round(cue.words[-1].end, 3)
            if idx + 1 < len(cues):
                assert cue.end <= cues[idx + 1].start

    # Explicit prosody+punctuation fallback when Stanza parser is unavailable
    monkeypatch.setattr(seg_service, "_get_stanza_pipeline", lambda code: None)
    fallback_cues, fb_method = segment_words_into_cues_with_info(
        _make_words("word1 word2 word3 word4 word5 word6 word7"),
        SegmentationConfig(max_words_per_line=4),
        language="mr",
    )
    assert "prosody" in fb_method
    assert all(1 <= len(c.words) <= 5 for c in fallback_cues)


def test_exporters_metrics_and_eval_missing_audio_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    exports_dir = tmp_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(eval_runner, "EXPORTS_DIR", exports_dir)

    segs = [
        {"start": 0.1, "end": 1.2, "text": "Hello, world!"},
        {"start": 1.25, "end": 2.3, "text": "Check {this} line."},
    ]
    srt = make_srt(segs)
    vtt = make_vtt(segs)
    ass = make_ass(segs)
    assert "00:00:00,100 --> 00:00:01,200" in srt
    assert "Hello, world!" in vtt
    assert "00:00:00.100 --> 00:00:01.200" in vtt
    assert "Dialogue: 0,0:00:01.25,0:00:02.30,Default,,0,0,0,,Check \\{this\\} line." in ass

    m = evaluate_transcript("मी डॉक्टरला भेटलो", "मी डॉक्टरला भेटलो")
    assert m.wer == 0.0 and m.cer == 0.0

    # Eval runner MUST explicitly report failed prerequisites when required audio is missing
    suite_file = tmp_path / "suite_missing.json"
    suite_file.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "missing_required_clip",
                        "category": "marathi_english",
                        "language": "marathi",
                        "script_mode": "marathi_native",
                        "audio_path": str(tmp_path / "does_not_exist.mp3"),
                        "reference_text": "test sentence",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rep = run_evaluation(
        engines=["indic_conformer"],
        suite_path=suite_file,
        enable_punctuation=False,
        enable_forced_alignment=False,
    )
    assert rep["missing_required_audio"] == 1
    assert rep["results"][0]["status"] == "failed_prerequisite"


def test_api_health_config_no_terminology_and_resegment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    storage_dir = tmp_path / "storage"
    jobs_dir = storage_dir / "jobs"
    exports_dir = storage_dir / "exports"
    projects_dir = tmp_path / "projects"
    for d in (storage_dir, jobs_dir, exports_dir, projects_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app_config, "SETTINGS_PATH", storage_dir / "settings.json")
    monkeypatch.setattr(app_main, "JOBS_DIR", jobs_dir)
    monkeypatch.setattr(app_main, "EXPORTS_DIR", exports_dir)

    client = TestClient(app_main.app)

    # Removed terminology endpoint must return 404
    assert client.get("/api/terminology").status_code == 404

    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert "ort_providers" in health
    assert "ct2_cuda_count" in health

    cfg = client.get("/api/config").json()
    for required_lang in ("auto", "marathi", "hindi", "english", "marathi_english", "hindi_english", "hinglish"):
        assert required_lang in cfg["languages"]
    for required_mode in (
        "preserve_mixed",
        "marathi_native",
        "marathi_roman",
        "marathi_english",
        "marathi_roman_mixed",
        "hindi_native",
        "hindi_roman",
        "hindi_english",
        "english",
        "hinglish",
    ):
        assert required_mode in cfg["script_modes"]
    assert "marathi_english" in cfg["language_script_options"]
    assert "hindi_english" in cfg["language_script_options"]
    assert "custom_vocab" not in cfg["settings"]
    assert "audio_enhancement" in cfg["settings"]

    # Seed fake job and verify 6-script + candidate re-segmentation without re-running ASR
    job_id = "unit_test_job"
    indic_words = _make_words("तुमचं बेसिक स्किनकेअर आहे")
    whisper_words = _make_words("तुमचं basic skincare आहे")
    fake_job = {
        "id": job_id,
        "status": "completed",
        "result": {
            "language": "mr",
            "requested_language": "marathi",
            "duration": 2.0,
            "indic_raw_words": [w.to_dict() for w in indic_words],
            "whisper_raw_words": [w.to_dict() for w in whisper_words],
            "words": [w.to_dict() for w in indic_words],
            "segments": [],
            "diagnostics": {},
        },
    }
    (jobs_dir / f"{job_id}.json").write_text(json.dumps(fake_job, ensure_ascii=False), encoding="utf-8")

    r_merged = client.post(
        f"/api/jobs/{job_id}/resegment",
        json={
            "source_candidate": "merged",
            "script_mode": "marathi_native",
            "max_words_per_line": 4,
            "enable_punctuation": False,
        },
    )
    assert r_merged.status_code == 200
    body_m = r_merged.json()
    assert body_m["script_text"] == "तुमचं basic skincare आहे"
    assert body_m["script_mode"] == "marathi_native"

    r_roman = client.post(
        f"/api/jobs/{job_id}/resegment",
        json={
            "source_candidate": "merged",
            "script_mode": "marathi_roman",
            "max_words_per_line": 4,
            "enable_punctuation": False,
        },
    )
    assert r_roman.status_code == 200
    roman_text = r_roman.json()["script_text"]
    assert not contains_devanagari(roman_text)
    assert roman_text == "Tumcha basic skincare aahe"

    # Mixed-script resegment preserves English words + timestamps, and invalid script_mode fails 400
    r_mix = client.post(
        f"/api/jobs/{job_id}/resegment",
        json={
            "source_candidate": "merged",
            "script_mode": "marathi_english",
            "max_words_per_line": 4,
            "enable_punctuation": False,
        },
    )
    assert r_mix.status_code == 200
    mix_body = r_mix.json()
    assert mix_body["script_mode"] == "marathi_english"
    assert mix_body["script_text"] == "तुमचं basic skincare आहे"
    orig_starts = [w.start for w in indic_words]
    reseg_starts = [w["start"] for seg in mix_body["segments"] for w in seg["words"]]
    assert reseg_starts == orig_starts

    r_bad_mode = client.post(
        f"/api/jobs/{job_id}/resegment",
        json={"source_candidate": "merged", "script_mode": "invalid_script_mode", "max_words_per_line": 4},
    )
    assert r_bad_mode.status_code == 400

    # Job cancel endpoint marks queued jobs cancelled cleanly
    cancel_resp = client.post(f"/api/jobs/{job_id}/cancel")
    assert cancel_resp.status_code == 200


def test_frontend_static_root_cors_and_security():
    # Single source of truth under frontend/public with zero Python/model artifacts
    frontend_root = app_config.FRONTEND_DIR
    public_dir = app_config.PUBLIC_DIR
    static_dir = app_config.STATIC_DIR
    assert public_dir == app_config.ROOT / "frontend" / "public"
    assert static_dir == public_dir / "static"
    assert (public_dir / "index.html").is_file()
    assert (static_dir / "style.css").is_file()
    assert (static_dir / "app.js").is_file()
    assert not (app_config.APP_DIR / "static").exists()

    frontend_files = [p for p in frontend_root.rglob("*") if p.is_file()]
    assert {p.suffix.lower() for p in frontend_files}.issubset({".html", ".css", ".js"})
    assert not any(p.name in ("requirements.txt", "pyproject.toml", "main.py") for p in frontend_files)

    client = TestClient(app_main.app)

    # Local static routes must return 200 OK
    assert client.get("/").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Strict CORS + Chrome Private Network Access preflight for exact Vercel production origin only
    pre = client.options(
        "/api/health",
        headers={
            "Origin": "https://subtitle-studio-sepia.vercel.app",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type,x-subtitle-studio-client",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert pre.status_code == 200
    assert pre.headers.get("access-control-allow-origin") == "https://subtitle-studio-sepia.vercel.app"
    assert pre.headers.get("access-control-allow-origin") != "*"
    assert pre.headers.get("access-control-allow-private-network") == "true"

    # Untrusted Origin and untrusted Host (DNS rebinding) must be blocked
    bad_origin = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert bad_origin.status_code == 403
    bad_host = client.get("/api/health", headers={"Host": "evil.example:8000"})
    assert bad_host.status_code == 403

    # State-changing request from Vercel origin requires explicit Subtitle Studio client header
    no_hdr = client.post(
        "/api/projects/fakeid/export",
        headers={"Origin": "https://subtitle-studio-sepia.vercel.app"},
        json={"segments": [], "format": "srt"},
    )
    assert no_hdr.status_code == 403

    ok_hdr = client.get(
        "/api/health",
        headers={"Origin": "https://subtitle-studio-sepia.vercel.app"},
    )
    assert ok_hdr.status_code == 200
    assert ok_hdr.headers.get("access-control-allow-origin") == "https://subtitle-studio-sepia.vercel.app"
    assert ok_hdr.headers.get("access-control-allow-private-network") == "true"


def test_redesigned_ui_jargon_removed_and_ids_consistent():
    import re

    html = (app_config.PUBLIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (app_config.STATIC_DIR / "app.js").read_text(encoding="utf-8")

    assert 'data-theme="light"' in html
    before_dev = html.split('id="devDiagnosticsSection"')[0].lower()
    forbidden = [
        "local workspace",
        "local transcription workspace",
        "local gpu",
        "processing pipeline",
        "accuracy-first",
        "ai4bharat",
        "whisper comparison",
        "asr engine",
        "model comparison",
        "accuracy note",
        "local mvp 0.4",
        "internal alignment",
    ]
    leaked = [label for label in forbidden if label in before_dev]
    assert leaked == [], f"Unexpected AI jargon exposed in normal UI: {leaked}"

    html_ids = re.findall(r'id="([^"]+)"', html)
    assert len(html_ids) == len(set(html_ids)), "Duplicate HTML element IDs found"
    for lang_val in ("auto", "marathi", "hindi", "english", "marathi_english", "hindi_english", "hinglish"):
        assert f'value="{lang_val}"' in html, f"Missing spoken language option: {lang_val}"
    for required_id in ("projectSort", "viewListBtn", "viewGridBtn", "projectsGridWrap", "cancelJobBtn", "progressFilename", "progressDuration"):
        assert required_id in html_ids

    js_refs = set(re.findall(r"""\$\(\s*['"]([^'"]+)['"]\s*\)""", js))
    missing = sorted(js_refs - set(html_ids))
    assert missing == [], f"Missing DOM IDs referenced by app.js: {missing}"


def test_multiword_subalignment_homophone_guards_and_provenance():
    # Multi-word (>3 words) English span + 2:1 compound merge + Marathi->English homophone rejection
    indic = [
        WordTiming(start=0.10, end=0.35, text="वेलकम"),
        WordTiming(start=0.38, end=0.58, text="बॅक"),
        WordTiming(start=0.60, end=0.72, text="टू"),
        WordTiming(start=0.74, end=0.84, text="द"),
        WordTiming(start=0.86, end=1.08, text="पार्ट"),
        WordTiming(start=1.10, end=1.30, text="ऑफ"),
        WordTiming(start=1.35, end=1.60, text="मायक्रो"),
        WordTiming(start=1.62, end=1.95, text="नीडलिंग"),
        WordTiming(start=2.05, end=2.35, text="तुमचे"),
        WordTiming(start=2.40, end=2.65, text="केस"),
        WordTiming(start=2.70, end=3.10, text="मजबूत"),
    ]
    whisper_mix = [
        WordTiming(start=0.12, end=0.36, text="वेलकम", probability=0.8),
        WordTiming(start=0.39, end=0.58, text="बॅक", probability=0.8),
        WordTiming(start=0.61, end=0.72, text="टू", probability=0.8),
        WordTiming(start=0.75, end=0.84, text="द", probability=0.8),
        WordTiming(start=0.87, end=1.08, text="पार्ट", probability=0.8),
        WordTiming(start=1.11, end=1.30, text="ऑफ", probability=0.8),
        WordTiming(start=1.36, end=1.96, text="microneedling", probability=0.9),
        WordTiming(start=2.06, end=2.35, text="तुमचे", probability=0.9),
        WordTiming(start=2.41, end=2.65, text="केस", probability=0.9),
        WordTiming(start=2.71, end=3.10, text="मजबूत", probability=0.9),
    ]
    whisper_en_validator = [
        WordTiming(start=0.11, end=0.35, text="Welcome", probability=0.85),
        WordTiming(start=0.38, end=0.58, text="back", probability=0.85),
        WordTiming(start=0.60, end=0.72, text="to", probability=0.90),
        WordTiming(start=0.74, end=0.84, text="the", probability=0.90),
        WordTiming(start=0.86, end=1.08, text="part", probability=0.88),
        WordTiming(start=1.10, end=1.30, text="of", probability=0.92),
        # Deliberate Marathi->English homophone trap ("केस" vs "case") inside validator
        WordTiming(start=2.40, end=2.65, text="case", probability=0.82),
    ]
    comp = compare_and_merge_candidates(
        indic,
        whisper_mix,
        secondary_is_all_roman=False,
        adopt_secondary_latin=True,
        english_validator_words=whisper_en_validator,
        primary_language="mr",
        primary_model_name="indic_conformer",
        secondary_model_name="whisper",
        validator_model_name="whisper_en_validator",
    )
    texts = [w.text for w in comp.merged_words]
    assert texts[:7] == ["Welcome", "back", "to", "the", "part", "of", "microneedling"]
    assert "केस" in texts and "case" not in texts
    assert comp.merged_words[6].raw_text == "मायक्रो नीडलिंग"
    assert comp.merged_words[6].spoken_language == "en"
    assert comp.merged_words[6].output_script == "Latin"
    assert comp.merged_words[6].review_status == "adopted_secondary_latin"

    # Guard against Hindi/Marathi false-Latin collisions ("ताकि"!="take", "थोड़ा"!="to the") while preserving valid English ("सेफ"->"safe")
    hi_prim = [
        WordTiming(start=0.10, end=0.40, text="ताकि", probability=0.9),
        WordTiming(start=0.50, end=0.90, text="थोड़ा", probability=0.9),
        WordTiming(start=1.00, end=1.40, text="सेफ", probability=0.9),
    ]
    hi_val = [
        WordTiming(start=0.10, end=0.40, text="take", probability=0.9),
        WordTiming(start=0.50, end=0.68, text="to", probability=0.9),
        WordTiming(start=0.70, end=0.90, text="the", probability=0.9),
        WordTiming(start=1.00, end=1.40, text="safe", probability=0.9),
    ]
    hi_comp = compare_and_merge_candidates(
        hi_prim,
        [],
        primary_language="hi",
        english_validator_words=hi_val,
    )
    assert [w.text for w in hi_comp.merged_words] == ["ताकि", "थोड़ा", "safe"]

    # Ensure alignment validation & WordTiming.to_dict preserve provenance fields
    repaired, _ = validate_and_repair_word_timings(comp.merged_words, audio_duration=3.5, language="mr")
    d6 = repaired[6].to_dict()
    assert d6["raw_text"] == "मायक्रो नीडलिंग"
    assert d6["spoken_language"] == "en"
    assert d6["review_status"] == "adopted_secondary_latin"

    # Verify mixed-script & honest proxy evaluation metrics + hardware snapshot
    m = evaluate_transcript("आज आपण basic skincare करूया", "आज आपण basic skincare करूया")
    assert m.word_match_score == 100.0
    spans = evaluate_mixed_script_spans("आज आपण basic skincare करूया", "आज आपण basic skincare करूया")
    assert spans["english_preservation_rate"] == 1.0
    assert spans["false_latin_on_indic"] == 0
    checks = evaluate_cue_and_meaning_checks("आज आपण basic skincare करूया", "आज आपण basic skincare करूया", [{"start": 0.0, "end": 1.2, "text": "आज आपण basic skincare", "words": ["आज", "आपण", "basic", "skincare"]}])
    assert checks["cues_exceeding_max_words"] == 0
    assert "NOT_INDEPENDENTLY_VALIDATED" in checks["semantic_coherence_status"]
    assert "NOT_VALIDATED_AGAINST_GOLD_TIMESTAMPS" in checks["timing_boundary_status"]
    hw = query_system_hardware()
    assert (hw.get("cpu_logical_cores") or 0) >= 1
