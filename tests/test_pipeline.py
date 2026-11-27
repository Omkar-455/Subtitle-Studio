from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import app
from app.models.base import WordTiming
from app.models.indic_conformer import ctc_tokens_to_words
from app.services.alignment import validate_and_repair_word_timings
from app.services.comparison import compare_and_merge_candidates
from app.services.exporter import make_ass, make_srt, make_vtt
from app.services.script_processor import apply_script_and_correction
from app.services.segmentation import SegmentationConfig, segment_words_into_cues
from app.services.terminology import apply_mixed_script_normalization
from eval.metrics import evaluate_transcript, word_timing_health


def test_word_alignment_and_tail_cap():
    words = [
        WordTiming(start=0.0, end=0.0, text="मित्रांनो,"),  # zero duration
        WordTiming(start=0.5, end=1.2, text="आज"),
        WordTiming(start=1.1, end=1.5, text="आपण"),  # overlap with previous
        WordTiming(start=2.0, end=7.5, text="त"),   # anomalous trailing stretch
    ]
    repaired, report = validate_and_repair_word_timings(words, audio_duration=8.0, language="mr")
    assert report.zero_duration_fixed >= 1
    assert report.overlaps_fixed >= 1
    assert report.anomalous_tails_capped >= 1
    health = word_timing_health(repaired)
    assert health["overlaps"] == 0
    assert health["zero_durations"] == 0
    assert repaired[-1].end < 3.5


def test_smart_segmentation_respects_max_words_and_pauses():
    words = [
        WordTiming(start=0.0, end=0.3, text="मित्रांनो,"),
        WordTiming(start=0.32, end=0.6, text="आज"),
        WordTiming(start=0.62, end=0.9, text="आपण"),
        WordTiming(start=0.92, end=1.1, text="एक"),
        WordTiming(start=1.12, end=1.5, text="important"),
        WordTiming(start=1.52, end=1.9, text="topic"),
        WordTiming(start=1.92, end=2.3, text="discuss"),
        WordTiming(start=2.32, end=2.7, text="करणार"),
        WordTiming(start=2.72, end=3.1, text="आहोत."),
    ]
    cues = segment_words_into_cues(words, SegmentationConfig(max_words_per_line=4), audio_duration=3.5)
    assert len(cues) >= 2
    assert all(len(c.words) <= 5 for c in cues)
    assert " ".join(c.text for c in cues) == "मित्रांनो, आज आपण एक important topic discuss करणार आहोत."
    for idx in range(len(cues) - 1):
        assert cues[idx].end <= cues[idx + 1].start
    # Verify exact word-level start/end preservation
    for c in cues:
        assert c.start == round(c.words[0].start, 3)
        assert c.end == round(c.words[-1].end, 3)


def test_meaning_based_segmentation_on_required_expressions():
    def _make_words(sentence: str, step: float = 0.28) -> list[WordTiming]:
        toks = sentence.split()
        return [
            WordTiming(start=round(i * step, 3), end=round(i * step + step - 0.02, 3), text=tok)
            for i, tok in enumerate(toks)
        ]

    # Exact 8 required expressions from specification
    expressions = [
        "Ma'am माझं तीन महिन्यावर लग्न आलं आहे",
        "आणि मला माझी skin चांगली करायची आहे",
        "तुमचं basic skincare routine आहे",
        "face wash moisturizer आणि lot of amount of sunscreen",
        "night ला depigmenting serum",
        "wedding च्या three months आधी",
        "vitamin C glutathione vitamin D3 omega-3 fatty acid",
        "chemical peeling microneedling HydraFacial carbon peel",
    ]

    for expr in expressions:
        words = _make_words(expr)
        cues = segment_words_into_cues(words, SegmentationConfig(max_words_per_line=4), audio_duration=len(words) * 0.3)
        # 1. Strict max 5 words per cue
        assert all(1 <= len(c.words) <= 5 for c in cues), f"Exceeded 5w on: {cues}"
        # 2. All original words preserved in exact order
        assert " ".join(c.text for c in cues) == expr
        # 3. No overlaps and exact word timestamps preserved
        for idx, c in enumerate(cues):
            assert c.start == round(c.words[0].start, 3)
            assert c.end == round(c.words[-1].end, 3)
            if idx + 1 < len(cues):
                assert c.end <= cues[idx + 1].start

    # 4. Specific phrase cohesion assertions (must NOT break connected phrases)
    c_lot = segment_words_into_cues(
        _make_words("face wash moisturizer आणि lot of amount of sunscreen"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert any("lot of amount of sunscreen" in c.text for c in c_lot), [c.text for c in c_lot]

    c_wed = segment_words_into_cues(
        _make_words("आपण चालू करूया wedding च्या three months आधी हे five supplements"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert any("wedding च्या three months आधी" in c.text for c in c_wed), [c.text for c in c_wed]

    c_routine = segment_words_into_cues(
        _make_words("तुमचं basic skincare routine आहे"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert len(c_routine) == 1 and c_routine[0].text == "तुमचं basic skincare routine आहे"

    c_night = segment_words_into_cues(
        _make_words("night ला depigmenting serum"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert len(c_night) == 1 and c_night[0].text == "night ला depigmenting serum"

    c_vit = segment_words_into_cues(
        _make_words("vitamin C glutathione vitamin D3 omega-3 fatty acid"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert not any(c.text.endswith("omega-3") or c.text.endswith("fatty") or c.text.endswith("vitamin") for c in c_vit), [c.text for c in c_vit]

    c_peel = segment_words_into_cues(
        _make_words("chemical peeling microneedling HydraFacial carbon peel"),
        SegmentationConfig(max_words_per_line=4),
    )
    assert not any(c.text.endswith("chemical") or c.text.endswith("carbon") for c in c_peel), [c.text for c in c_peel]


def test_real_recorded_jobs_segmentation_invariants():
    from app.main import JOBS_DIR
    for jid in ("2b7af69bff64", "82949ec832cf"):
        path = JOBS_DIR / f"{jid}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        res = data["result"]
        words = [WordTiming(start=w["start"], end=w["end"], text=w["text"], source=w.get("source", "asr")) for w in res["words"]]
        cues = segment_words_into_cues(words, SegmentationConfig(max_words_per_line=4), audio_duration=res["duration"])
        assert all(1 <= len(c.words) <= 5 for c in cues)
        assert " ".join(c.text for c in cues) == " ".join(w.text for w in words)
        for idx in range(len(cues) - 1):
            assert cues[idx].end <= cues[idx + 1].start


def test_script_modes_and_safe_correction():
    sample = "मित्रांनो, आज आपण एक important topic discuss करणार आहोत."
    words = [WordTiming(start=i * 0.3, end=(i + 1) * 0.3, text=t) for i, t in enumerate(sample.split())]

    native = " ".join(w.text for w in apply_script_and_correction(words, script_mode="marathi_native", language="marathi"))
    assert native == sample

    hindi_native = " ".join(w.text for w in apply_script_and_correction(words, script_mode="hindi_native", language="hindi"))
    assert hindi_native == sample

    roman = " ".join(w.text for w in apply_script_and_correction(words, script_mode="roman_hinglish", language="marathi"))
    assert roman == "Mitranno, aaj apan ek important topic discuss karnaar aahot."


def test_mixed_script_terminology_and_comparison():
    indic = [
        WordTiming(start=0.0, end=0.4, text="त्यामध्ये"),
        WordTiming(start=0.4, end=0.8, text="तुमचं"),
        WordTiming(start=0.8, end=1.1, text="बेसिक"),
        WordTiming(start=1.1, end=1.4, text="स्किन"),
        WordTiming(start=1.4, end=1.6, text="के"),
        WordTiming(start=1.6, end=2.0, text="रुटीन"),
        WordTiming(start=2.0, end=2.3, text="आहे"),
        WordTiming(start=2.3, end=2.8, text="हायड्राफिशियल"),
    ]
    whisper = [
        WordTiming(start=0.0, end=0.4, text="तामदे"),
        WordTiming(start=0.4, end=0.8, text="तुम्छ"),
        WordTiming(start=0.8, end=1.1, text="basic"),
        WordTiming(start=1.1, end=1.6, text="skincare"),
        WordTiming(start=1.6, end=2.0, text="routine"),
        WordTiming(start=2.0, end=2.3, text="आहे"),
    ]
    comp = compare_and_merge_candidates(indic, whisper, custom_vocab=["HydraFacial"])
    merged_text = " ".join(w.text for w in comp.merged_words)
    assert merged_text == "त्यामध्ये तुमचं basic skincare routine आहे HydraFacial"
    assert len(comp.disagreements) >= 2
    assert any(d.reason == "indic_only" and "हायड्राफिशियल" in d.indic_text for d in comp.disagreements)


def test_custom_vocab_does_not_replace_native_marathi():
    words = [
        WordTiming(start=0.0, end=0.4, text="तुम्हाला"),
        WordTiming(start=0.4, end=0.8, text="आणि"),
        WordTiming(start=0.8, end=1.2, text="ग्लुटाथिओन"),
    ]
    norm, changes = apply_mixed_script_normalization(words, custom_vocab=["glutathione", "tan"])
    assert [w.text for w in norm] == ["तुम्हाला", "आणि", "glutathione"]
    assert len(changes) == 1


def test_exporters_preserve_commas_in_vtt():
    segs = [
        {"start": 0.0, "end": 1.25, "text": "मित्रांनो, आज आपण"},
        {"start": 1.3, "end": 2.6, "text": "important topic, discuss"},
    ]
    srt = make_srt(segs)
    vtt = make_vtt(segs)
    ass = make_ass(segs)

    assert "00:00:00,000 --> 00:00:01,250" in srt
    assert "WEBVTT" in vtt
    assert "00:00:00.000 --> 00:00:01.250" in vtt
    assert "मित्रांनो, आज आपण" in vtt
    assert "important topic, discuss" in vtt
    assert "Dialogue: 0,0:00:00.00,0:00:01.25" in ass


def test_ctc_tokens_to_words_grouping():
    tokens = [" म", "ॅ", "म", " ", "मा", "झ", "ं", " ती", "न"]
    timestamps = [0.16, 0.20, 0.32, 0.40, 0.48, 0.56, 0.64, 0.76, 0.84]
    words = ctc_tokens_to_words(tokens, timestamps, chunk_duration=2.0)
    assert [w.text for w in words] == ["मॅम", "माझं", "तीन"]
    assert words[0].start == 0.16
    assert words[0].end <= words[1].start
    assert all(w.source == "ctc" for w in words)


def test_eval_metrics():
    m = evaluate_transcript("मित्रांनो, आज आपण.", "मित्रांनो आज आपण")
    assert m.wer == 0.0
    assert m.cer == 0.0


def test_api_health_config_and_resegment():
    client = TestClient(app)
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    assert "settings" in r_cfg.json()
    assert len(r_cfg.json()["engines"]) >= 4

    r_term = client.get("/api/terminology")
    assert r_term.status_code == 200
    assert len(r_term.json()["entries"]) >= 20

    # Test resegment + export flow using synthetic persisted job
    from app.main import JOBS_DIR
    job_id = "pytest_dummy"
    job_payload = {
        "id": job_id,
        "filename": "dummy.wav",
        "status": "completed",
        "progress": 100,
        "message": "done",
        "result": {
            "language": "mr",
            "duration": 3.0,
            "raw_words": [
                {"start": 0.0, "end": 0.3, "text": "मित्रांनो,", "source": "asr"},
                {"start": 0.35, "end": 0.6, "text": "आज", "source": "asr"},
                {"start": 0.65, "end": 0.9, "text": "आपण", "source": "asr"},
                {"start": 0.95, "end": 1.2, "text": "एक", "source": "asr"},
                {"start": 1.25, "end": 1.6, "text": "important", "source": "asr"},
                {"start": 1.65, "end": 2.0, "text": "topic", "source": "asr"},
            ],
            "segments": [],
        },
    }
    job_file = JOBS_DIR / f"{job_id}.json"
    job_file.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
    try:
        res = client.post(
            f"/api/jobs/{job_id}/resegment",
            json={"max_words_per_line": 3, "script_mode": "roman", "use_correction": False},
        )
        assert res.status_code == 200
        body = res.json()
        assert 2 <= len(body["segments"]) <= 3
        assert all(len(s["text"].split()) <= 3 for s in body["segments"])
        assert "Mitranno, aaj" in body["script_text"]

        exp = client.post(
            f"/api/jobs/{job_id}/export",
            json={"segments": body["segments"], "format": "vtt"},
        )
        assert exp.status_code == 200
        dl = client.get(exp.json()["download_url"])
        assert dl.status_code == 200
        assert "Mitranno, aaj apan" in dl.text
        assert "ek important topic" in dl.text
    finally:
        job_file.unlink(missing_ok=True)


def test_hindi_hinglish_loanword_comparison_and_script_modes():
    from app.services.terminology import load_terminology

    whisper_hi = [
        WordTiming(start=0.0, end=0.3, text="क्या"),
        WordTiming(start=0.3, end=0.6, text="बोलना"),
        WordTiming(start=0.6, end=0.9, text="था।"),
        WordTiming(start=1.0, end=1.4, text="जनरली"),
        WordTiming(start=1.4, end=1.8, text="कॉलेज"),
        WordTiming(start=1.8, end=2.1, text="में"),
        WordTiming(start=2.1, end=2.6, text="इंजीनेरिंग"),
        WordTiming(start=2.6, end=2.8, text="या"),
        WordTiming(start=2.8, end=3.2, text="बीसीए"),
        WordTiming(start=3.2, end=3.6, text="कंप्यूटर"),
        WordTiming(start=3.6, end=4.0, text="साइंस"),
        WordTiming(start=4.0, end=4.5, text="स्पेसिफिकली"),
        WordTiming(start=4.5, end=4.8, text="स्ट्रोंड्स"),
        WordTiming(start=4.8, end=5.1, text="को"),
        WordTiming(start=5.1, end=5.4, text="पियर"),
        WordTiming(start=5.4, end=5.8, text="प्रेशर"),
        WordTiming(start=5.8, end=6.1, text="और"),
        WordTiming(start=6.1, end=6.5, text="आफलाइन"),
        WordTiming(start=6.5, end=6.9, text="सीट्स"),
        WordTiming(start=6.9, end=7.2, text="काफी"),
        WordTiming(start=7.2, end=7.6, text="लिमिटेड"),
        WordTiming(start=7.6, end=7.9, text="बताए"),
        WordTiming(start=7.9, end=8.1, text="कि"),
        WordTiming(start=8.1, end=8.5, text="कॉलेज"),
        WordTiming(start=8.5, end=8.9, text="faculties"),
    ]
    hinglish_ct2 = [
        WordTiming(start=0.0, end=0.3, text="kya"),
        WordTiming(start=0.3, end=0.6, text="bolna"),
        WordTiming(start=0.6, end=0.9, text="tha"),
        WordTiming(start=1.0, end=1.4, text="generally"),
        WordTiming(start=1.4, end=1.8, text="college"),
        WordTiming(start=1.8, end=2.1, text="mein"),
        WordTiming(start=2.1, end=2.6, text="engineering"),
        WordTiming(start=2.6, end=2.8, text="ya"),
        WordTiming(start=2.8, end=3.2, text="BCA"),
        WordTiming(start=3.2, end=3.6, text="computer"),
        WordTiming(start=3.6, end=4.0, text="science"),
        WordTiming(start=4.0, end=4.5, text="specifically"),
        WordTiming(start=4.5, end=4.8, text="students"),
        WordTiming(start=4.8, end=5.1, text="ko"),
        WordTiming(start=5.1, end=5.4, text="peer"),
        WordTiming(start=5.4, end=5.8, text="pressure"),
        WordTiming(start=5.8, end=6.1, text="aur"),
        WordTiming(start=6.1, end=6.5, text="offline"),
        WordTiming(start=6.5, end=6.9, text="seats"),
        WordTiming(start=6.9, end=7.2, text="kaaphi"),
        WordTiming(start=7.2, end=7.6, text="limited"),
        WordTiming(start=7.6, end=8.1, text="bataie"),
        WordTiming(start=8.1, end=8.5, text="college"),
        WordTiming(start=8.5, end=8.9, text="faculty"),
    ]
    comp = compare_and_merge_candidates(
        whisper_hi,
        hinglish_ct2,
        terminology=load_terminology(),
        allow_only_loanword_transfer=True,
    )
    native = " ".join(w.text for w in apply_script_and_correction(comp.merged_words, script_mode="hindi_native", language="hindi"))
    roman = " ".join(w.text for w in apply_script_and_correction(comp.merged_words, script_mode="roman_hinglish", language="hindi"))

    # Native Hindi keeps Hindi in Devanagari and English terminology in Roman
    assert "क्या बोलना था।" in native
    assert "और offline seats काफी limited बताए कि college faculties" in native
    assert "bataie" not in native
    assert "nahin" not in native and "kaaphi" not in native
    for term in ("generally", "college", "engineering", "BCA", "computer science", "specifically", "students", "peer pressure", "offline", "seats", "limited"):
        assert term in native
        assert term.lower() in roman.lower()

    assert roman == (
        "Kya bolna tha. Generally college mein engineering ya BCA computer science "
        "specifically students ko peer pressure aur offline seats kaafi limited bataye ki college faculties"
    )


def test_medial_schwa_deletion_and_danda_punctuation():
    from app.services.script_processor import devanagari_word_to_roman

    assert devanagari_word_to_roman("निकलना") == "nikalna"
    assert devanagari_word_to_roman("समझना") == "samajhna"
    assert devanagari_word_to_roman("बदलते") == "badalte"
    assert devanagari_word_to_roman("लगता") == "lagta"
    assert devanagari_word_to_roman("पसंद") == "pasand"
    assert devanagari_word_to_roman("था।") == "tha."


def test_api_hindi_hinglish_candidate_switching():
    from app.main import JOBS_DIR

    client = TestClient(app)
    job_id = "pytest_hinglish_dummy"
    job_payload = {
        "id": job_id,
        "filename": "dummy_hi.mp3",
        "status": "completed",
        "progress": 100,
        "message": "done",
        "result": {
            "language": "hi",
            "requested_language": "hindi",
            "duration": 3.0,
            "comparison_mode": "hindi_hinglish",
            "raw_words": [],
            "whisper_raw_words": [
                {"start": 0.0, "end": 0.3, "text": "आप", "source": "asr"},
                {"start": 0.3, "end": 0.6, "text": "सिर्फ", "source": "asr"},
                {"start": 0.6, "end": 1.0, "text": "कॉलेज", "source": "asr"},
                {"start": 1.0, "end": 1.4, "text": "पे", "source": "asr"},
                {"start": 1.4, "end": 1.8, "text": "सीट्स", "source": "asr"},
                {"start": 1.8, "end": 2.2, "text": "लिमिटेड", "source": "asr"},
            ],
            "hinglish_raw_words": [
                {"start": 0.0, "end": 0.3, "text": "aap", "source": "asr"},
                {"start": 0.3, "end": 0.6, "text": "sirph", "source": "asr"},
                {"start": 0.6, "end": 1.0, "text": "college", "source": "asr"},
                {"start": 1.0, "end": 1.4, "text": "pe", "source": "asr"},
                {"start": 1.4, "end": 1.8, "text": "seats", "source": "asr"},
                {"start": 1.8, "end": 2.2, "text": "limited", "source": "asr"},
            ],
            "segments": [],
        },
    }
    job_file = JOBS_DIR / f"{job_id}.json"
    job_file.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
    try:
        r_merged_hi = client.post(
            f"/api/jobs/{job_id}/resegment",
            json={"source_candidate": "merged", "script_mode": "hindi_native", "max_words_per_line": 4},
        )
        assert r_merged_hi.status_code == 200
        assert r_merged_hi.json()["script_text"] == "आप सिर्फ college पे seats limited"
        assert all(len(s["text"].split()) <= 5 for s in r_merged_hi.json()["segments"])

        r_merged_rom = client.post(
            f"/api/jobs/{job_id}/resegment",
            json={"source_candidate": "merged", "script_mode": "roman_hinglish", "max_words_per_line": 4},
        )
        assert r_merged_rom.status_code == 200
        assert r_merged_rom.json()["script_text"] == "Aap sirf college pe seats limited"

        r_ct2 = client.post(
            f"/api/jobs/{job_id}/resegment",
            json={"source_candidate": "hinglish_ct2", "script_mode": "roman_hinglish", "max_words_per_line": 4},
        )
        assert r_ct2.status_code == 200
        assert "sirph college pe seats limited" in r_ct2.json()["script_text"]
    finally:
        job_file.unlink(missing_ok=True)


def test_marathi_dermatology_contextual_mixed_script_and_review_flags():
    from app.services.terminology import load_terminology

    sample_tokens = (
        "वेडिंग ग्लो विथ डॉट श्वेता प टू मध्ये आज आपण स्किन ट्रेटमेट रेट करणार आहोत "
        "फर्स्ट इ हइड्राफिशियल इनस्टेंटलो थ्री मों आधी केमिकल पिल न ऑन टेन "
        "टनिंगडलनेस लेसर हेयर रेडक्शन टेन ऑन टन वॅक्सिनमुळे येणारे पुरळं रेडनेस "
        "मायक्रो नडलिंग सेवन ऑन टेन एनलॉचड फोर्स कनेस प्रोड स्किनवाल्यानी टाळावं "
        "झीरो ऑन टेन ॅकने ब्रेकआउट्स डरमॅटोलॉजिस्टला विसिट करा"
    ).split()
    words = [WordTiming(start=round(i * 0.4, 3), end=round(i * 0.4 + 0.35, 3), text=t, source="ctc") for i, t in enumerate(sample_tokens)]

    uncertain: list[dict] = []
    norm_words, changes = apply_mixed_script_normalization(
        words, terminology=load_terminology(), uncertain_out=uncertain
    )
    out_text = " ".join(w.text for w in norm_words)

    for expected in (
        "Wedding Glow with Dr. Shweta part two मध्ये",
        "आज आपण skin treatment rate करणार आहोत",
        "First is HydraFacial",
        "instant glow",
        "three months आधी",
        "chemical peel",
        "nine on ten",
        "tanning dullness",
        "laser hair reduction ten on ten",
        "waxing मुळे येणारे पुरळं redness",
        "microneedling seven on ten",
        "enlarged pores",
        "acne-prone skin वाल्यानी टाळावं",
        "zero on ten acne breakouts",
        "Dermatologist ला visit करा",
    ):
        assert expected in out_text, f"Missing '{expected}' in:\n{out_text}"

    # Verify non-empty word timestamps remain strictly ordered and non-overlapping
    assert word_timing_health(norm_words)["overlaps"] == 0
    assert any(u["reason"] == "uncertain_terminology" for u in uncertain)
    assert any(c.reason == "contextual_terminology" for c in changes)

    # Also verify CTC variant 2 ("ग्लोविथ", "हाड्राफिशियल", "एनलॉजड पोर्स", "कनेस प्रोन", "वापरणंीरो ऑन टेन", "कने ब्रेकआउट्स")
    ctc_v2 = (
        "वेडिंग ग्लोविथ डॉक्टर श्वेता पार्ट टू मध्ये हाड्राफिशियल इनस्टेनट क्लो साठी "
        "एटलीस्ट टू टू थ्री मं्स आधी थ्री टू सिक्स मंथ् आधी "
        "लेसर हेयर रडक्शन एनलॉजड पोर्स कनेस प्रोन स्किन वाल्यानी फिफ् वन वापरणंीरो ऑन टेन कने ब्रेकआउट्स"
    ).split()
    v2_words = [WordTiming(start=round(i * 0.4, 3), end=round(i * 0.4 + 0.35, 3), text=t, source="ctc") for i, t in enumerate(ctc_v2)]
    v2_norm, _ = apply_mixed_script_normalization(v2_words, terminology=load_terminology(), uncertain_out=[])
    v2_text = " ".join(w.text for w in v2_norm)
    for exp in (
        "Wedding Glow with Dr. Shweta part two मध्ये",
        "HydraFacial instant glow साठी",
        "at least two to three months आधी three to six months आधी",
        "laser hair reduction enlarged pores acne-prone skin वाल्यानी",
        "Fifth one वापरणं zero on ten acne breakouts",
    ):
        assert exp in v2_text, f"Missing '{exp}' in:\n{v2_text}"


def test_contextual_rules_do_not_blindly_replace_standalone_ambiguous_words():
    from app.services.terminology import load_terminology

    # Standalone 'फोर्स' (force), 'न' (not), 'मों', 'वॅक्सिन' (vaccine outside dermatology context) MUST stay Devanagari
    words = [
        WordTiming(start=0.0, end=0.4, text="पोलीस"),
        WordTiming(start=0.4, end=0.8, text="फोर्स"),
        WordTiming(start=0.8, end=1.2, text="न"),
        WordTiming(start=1.2, end=1.6, text="मों"),
        WordTiming(start=1.6, end=2.0, text="वॅक्सिन"),
        WordTiming(start=2.0, end=2.4, text="घ्या"),
    ]
    norm_words, _ = apply_mixed_script_normalization(words, terminology=load_terminology())
    assert [w.text for w in norm_words] == ["पोलीस", "फोर्स", "न", "मों", "वॅक्सिन", "घ्या"]


def test_api_resegment_stores_three_transcript_stages():
    from app.main import JOBS_DIR

    client = TestClient(app)
    job_id = "pytest_reel2_stages"
    job_payload = {
        "id": job_id,
        "filename": "BangHospM3Reel2.mp3",
        "status": "completed",
        "progress": 100,
        "message": "done",
        "result": {
            "language": "mr",
            "duration": 5.0,
            "raw_text": "केमिकल पिल टनिंगडलनेस वॅक्सिनमुळे पुरळं डरमॅटोलॉजिस्टला विसिट",
            "indic_raw_text": "केमिकल पिल टनिंगडलनेस वॅक्सिनमुळे पुरळं डरमॅटोलॉजिस्टला विसिट",
            "indic_raw_words": [
                {"start": 0.0, "end": 0.5, "text": "केमिकल", "source": "ctc"},
                {"start": 0.5, "end": 1.0, "text": "पिल", "source": "ctc"},
                {"start": 1.0, "end": 1.8, "text": "टनिंगडलनेस", "source": "ctc"},
                {"start": 1.8, "end": 2.4, "text": "वॅक्सिनमुळे", "source": "ctc"},
                {"start": 2.4, "end": 2.9, "text": "पुरळं", "source": "ctc"},
                {"start": 2.9, "end": 3.8, "text": "डरमॅटोलॉजिस्टला", "source": "ctc"},
                {"start": 3.8, "end": 4.4, "text": "विसिट", "source": "ctc"},
            ],
            "raw_words": [],
            "comparison": {"disagreements": [], "terminology_changes": [], "whisper_evidence_transfers": 0, "disagreement_count": 0},
            "segments": [],
        },
    }
    job_file = JOBS_DIR / f"{job_id}.json"
    job_file.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")
    try:
        r = client.post(
            f"/api/jobs/{job_id}/resegment",
            json={"source_candidate": "indic_conformer", "script_mode": "marathi_native", "max_words_per_line": 4},
        )
        assert r.status_code == 200
        body = r.json()
        assert body["normalized_mixed_text"] == "chemical peel tanning dullness waxing मुळे पुरळं Dermatologist ला visit"
        assert body["script_text"] == body["normalized_mixed_text"]

        saved = client.get(f"/api/jobs/{job_id}").json()["result"]
        assert saved["indic_raw_text"] == "केमिकल पिल टनिंगडलनेस वॅक्सिनमुळे पुरळं डरमॅटोलॉजिस्टला विसिट"
        assert saved["normalized_mixed_text"] == "chemical peel tanning dullness waxing मुळे पुरळं Dermatologist ला visit"
        assert saved["comparison"]["disagreement_count"] >= 1
    finally:
        job_file.unlink(missing_ok=True)

