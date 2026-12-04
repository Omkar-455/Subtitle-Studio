"""Measure cold process startup + first-run latency vs warm in-process latency honestly on a real clip."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from app.config import EXPORTS_DIR, ROOT, StudioSettings, configure_cuda_dll_paths

configure_cuda_dll_paths()


def main() -> None:
    from eval.dataset import load_eval_suite

    cases = [c for c in load_eval_suite() if c.audio_path and c.resolved_audio_path() and c.resolved_audio_path().exists()]
    if not cases:
        raise SystemExit("No real audio benchmark clip found.")

    case = cases[0]
    audio_path = case.resolved_audio_path()

    # 1. Cold run: fresh Python interpreter loading runtime + Whisper Large-v3 + transcribing real clip
    cold_script = f"""
import time, json
from pathlib import Path
from app.config import StudioSettings, configure_cuda_dll_paths
configure_cuda_dll_paths()
from app.models.registry import REGISTRY
from app.services.audio import extract_mono_wav, enhance_audio_wav
t0 = time.perf_counter()
wav, dur, _ = extract_mono_wav(Path({json.dumps(str(audio_path))}), use_cache=True)
asr_wav, _, _ = enhance_audio_wav(wav, mode="auto")
eng = REGISTRY.get_engine(StudioSettings(engine="whisper"))
res = eng.transcribe(asr_wav, language={json.dumps(case.language)}, beam_size=2)
t1 = time.perf_counter()
print(json.dumps({{"cold_total_sec": round(t1 - t0, 3), "load_sec": round(res.model_load_sec, 3), "transcribe_sec": round(res.transcribe_sec, 3), "duration_sec": round(dur, 3), "device": res.device}}))
"""
    t_cold0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-c", cold_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    cold_sub_wall = round(time.perf_counter() - t_cold0, 3)
    cold_stats = json.loads(proc.stdout.strip().splitlines()[-1])

    # 2. Warm run inside current process (first load, then second hot pass cleanly)
    from app.models.registry import REGISTRY
    from app.services.audio import enhance_audio_wav, extract_mono_wav

    wav, dur, _ = extract_mono_wav(audio_path, use_cache=True)
    asr_wav, _, _ = enhance_audio_wav(wav, mode="auto")
    eng = REGISTRY.get_engine(StudioSettings(engine="whisper"))
    _ = eng.transcribe(asr_wav, language=case.language, beam_size=2)  # ensure resident

    t_w0 = time.perf_counter()
    warm_res = eng.transcribe(asr_wav, language=case.language, beam_size=2)
    warm_sec = round(time.perf_counter() - t_w0, 3)
    REGISTRY.unload_all()

    out = {
        "case_id": case.id,
        "engine": "whisper",
        "device": warm_res.device,
        "audio_duration_sec": round(dur, 3),
        "cold_subprocess_wall_sec": cold_sub_wall,
        "cold_sec": cold_stats["cold_total_sec"],
        "cold_model_load_sec": cold_stats["load_sec"],
        "cold_transcribe_sec": cold_stats["transcribe_sec"],
        "warm_sec": warm_sec,
        "warm_transcribe_sec": round(warm_res.transcribe_sec, 3),
    }
    target = EXPORTS_DIR / "cold_warm_benchmark.json"
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
