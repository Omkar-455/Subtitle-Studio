from __future__ import annotations

import hashlib
import json
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from app.config import CACHE_DIR


@dataclass
class AudioProbe:
    duration: float
    sample_rate: int
    channels: int
    codec: str


@dataclass
class AudioChunk:
    path: Path
    offset_sec: float
    duration_sec: float


def compute_file_hash(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk_bytes):
            hasher.update(block)
    return hasher.hexdigest()[:16]


def probe_media(input_path: Path) -> AudioProbe:
    """Inspect duration and audio stream metadata using ffprobe."""
    command = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        return AudioProbe(duration=0.0, sample_rate=0, channels=0, codec="unknown")
    try:
        data = json.loads(result.stdout)
        fmt_dur = float(data.get("format", {}).get("duration") or 0.0)
        audio_stream = next(
            (s for s in data.get("streams", []) if s.get("codec_type") == "audio"),
            {},
        )
        sr = int(audio_stream.get("sample_rate") or 0)
        ch = int(audio_stream.get("channels") or 0)
        codec = str(audio_stream.get("codec_name") or "unknown")
        dur = fmt_dur or float(audio_stream.get("duration") or 0.0)
        return AudioProbe(duration=dur, sample_rate=sr, channels=ch, codec=codec)
    except Exception:
        return AudioProbe(duration=0.0, sample_rate=0, channels=0, codec="unknown")


def wav_duration(wav_path: Path) -> float:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0
    except Exception:
        return probe_media(wav_path).duration


def extract_mono_wav(
    input_path: Path,
    use_cache: bool = True,
    cache_dir: Path | None = None,
) -> tuple[Path, float, bool]:
    """Extract 16kHz mono PCM s16le WAV via FFmpeg, caching by content hash.

    Returns (wav_path, duration_sec, cache_hit).
    """
    target_cache = cache_dir or CACHE_DIR
    target_cache.mkdir(parents=True, exist_ok=True)
    file_hash = compute_file_hash(input_path)
    cached_wav = target_cache / f"{file_hash}_16k.wav"

    if use_cache and cached_wav.exists() and cached_wav.stat().st_size > 44:
        dur = wav_duration(cached_wav)
        if dur > 0:
            return cached_wav, dur, True

    temp_wav = target_cache / f"{file_hash}_16k.tmp.wav"
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(temp_wav),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        temp_wav.unlink(missing_ok=True)
        raise RuntimeError(
            "FFmpeg audio extraction failed. Ensure the uploaded file contains a valid audio stream. "
            + result.stderr[-800:]
        )

    temp_wav.replace(cached_wav)
    dur = wav_duration(cached_wav)
    if dur <= 0:
        raise RuntimeError("Extracted audio is empty (0 seconds). Check the uploaded media file.")
    return cached_wav, dur, False


import re

def find_silence_split_points(wav_path: Path, total_duration: float, target_chunk_sec: float = 20.0) -> list[float]:
    """Use FFmpeg silencedetect to choose natural split timestamps near target_chunk_sec."""
    if total_duration <= target_chunk_sec + 4.0:
        return [0.0, total_duration]

    cmd = [
        "ffmpeg", "-i", str(wav_path),
        "-af", "silencedetect=noise=-42dB:d=0.18",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    mids: list[float] = []
    cur_start: float | None = None
    for line in res.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            cur_start = float(m_start.group(1))
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and cur_start is not None:
            end_t = float(m_end.group(1))
            mids.append((cur_start + end_t) / 2.0)
            cur_start = None

    points = [0.0]
    cursor = 0.0
    while total_duration - cursor > target_chunk_sec + 4.0:
        ideal = cursor + target_chunk_sec
        candidates = [m for m in mids if cursor + 6.0 <= m <= cursor + target_chunk_sec + 6.0]
        if candidates:
            chosen = min(candidates, key=lambda m: abs(m - ideal))
        else:
            chosen = ideal
        points.append(round(chosen, 3))
        cursor = chosen
    points.append(round(total_duration, 3))
    return points


def split_wav_into_chunks(
    wav_path: Path,
    total_duration: float,
    chunk_length_sec: int,
    work_dir: Path,
) -> list[AudioChunk]:
    """Split a long WAV file at natural silence boundaries preserving exact offset timestamps."""
    if chunk_length_sec <= 0 or total_duration <= chunk_length_sec + 4.0:
        return [AudioChunk(path=wav_path, offset_sec=0.0, duration_sec=total_duration)]

    split_points = find_silence_split_points(wav_path, total_duration, float(chunk_length_sec))
    chunks: list[AudioChunk] = []
    for idx in range(len(split_points) - 1):
        offset = split_points[idx]
        end_t = split_points[idx + 1]
        dur = max(0.1, end_t - offset)
        chunk_path = work_dir / f"{wav_path.stem}_chunk_{idx:04d}.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{offset:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(wav_path),
            "-c",
            "copy",
            str(chunk_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"FFmpeg chunking failed at offset {offset:.2f}s: {res.stderr[-500:]}")
        actual_dur = wav_duration(chunk_path) or dur
        chunks.append(AudioChunk(path=chunk_path, offset_sec=offset, duration_sec=actual_dur))
    return chunks


def cleanup_cache(max_files: int = 24, cache_dir: Path | None = None) -> None:
    """Keep extracted WAV cache bounded to avoid unbounded disk growth."""
    target_cache = cache_dir or CACHE_DIR
    files = sorted(target_cache.glob("*_16k.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[max_files:]:
        stale.unlink(missing_ok=True)
    for tmp in target_cache.glob("*.tmp.wav"):
        tmp.unlink(missing_ok=True)
