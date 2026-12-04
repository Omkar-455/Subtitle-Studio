from __future__ import annotations

import hashlib
import json
import re
import subprocess
import wave
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from app.config import CACHE_DIR
from app.models.base import WordTiming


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
    core_start_sec: float = 0.0
    core_end_sec: float = 0.0
    has_left_overlap: bool = False
    has_right_overlap: bool = False


@dataclass
class AudioQualityReport:
    duration_sec: float
    rms_dbfs: float
    peak_dbfs: float
    clipped_samples: int
    clipping_ratio: float
    noise_floor_dbfs: float
    speech_level_dbfs: float
    estimated_snr_db: float
    is_noisy: bool
    is_quiet: bool
    has_clipping: bool
    recommended_enhancement: str  # "none" | "loudnorm" | "denoise_and_norm"
    applied_enhancement: str = "none"

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": round(self.duration_sec, 3),
            "rms_dbfs": round(self.rms_dbfs, 2),
            "peak_dbfs": round(self.peak_dbfs, 2),
            "clipped_samples": self.clipped_samples,
            "clipping_ratio": round(self.clipping_ratio, 6),
            "noise_floor_dbfs": round(self.noise_floor_dbfs, 2),
            "speech_level_dbfs": round(self.speech_level_dbfs, 2),
            "estimated_snr_db": round(self.estimated_snr_db, 2),
            "is_noisy": self.is_noisy,
            "is_quiet": self.is_quiet,
            "has_clipping": self.has_clipping,
            "recommended_enhancement": self.recommended_enhancement,
            "applied_enhancement": self.applied_enhancement,
        }


def compute_file_hash(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk_bytes):
            hasher.update(block)
    return hasher.hexdigest()[:16]


def _probe_media_pyav(input_path: Path) -> AudioProbe:
    """Fallback media probe via bundled PyAV when ffprobe binary is intentionally omitted."""
    try:
        import av

        with av.open(str(input_path)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            dur = float(container.duration / 1_000_000.0) if container.duration else 0.0
            if audio_stream is None:
                return AudioProbe(duration=dur, sample_rate=0, channels=0, codec="unknown")
            if not dur and audio_stream.duration and audio_stream.time_base:
                dur = float(audio_stream.duration * audio_stream.time_base)
            sr = int(getattr(audio_stream, "sample_rate", 0) or 0)
            ch = int(getattr(audio_stream, "channels", 0) or 0)
            codec = str(getattr(audio_stream.codec_context, "name", "unknown") or "unknown")
            return AudioProbe(duration=dur, sample_rate=sr, channels=ch, codec=codec)
    except Exception:
        return AudioProbe(duration=0.0, sample_rate=0, channels=0, codec="unknown")


def probe_media(input_path: Path) -> AudioProbe:
    """Inspect duration and audio stream metadata using ffprobe with PyAV fallback."""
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
    try:
        result = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        return _probe_media_pyav(input_path)
    if result.returncode != 0:
        return _probe_media_pyav(input_path)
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
        return _probe_media_pyav(input_path)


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
    """Extract 16kHz mono PCM s16le WAV via FFmpeg, caching by content hash."""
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


def analyze_audio_quality(wav_path: Path) -> AudioQualityReport:
    """Measure loudness, clipping, noise floor, and frame-based SNR on 16kHz WAV."""
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1)
    n = len(samples)
    dur = float(n) / float(sr) if sr else 0.0
    if n == 0 or sr <= 0:
        return AudioQualityReport(
            duration_sec=0.0,
            rms_dbfs=-90.0,
            peak_dbfs=-90.0,
            clipped_samples=0,
            clipping_ratio=0.0,
            noise_floor_dbfs=-90.0,
            speech_level_dbfs=-90.0,
            estimated_snr_db=0.0,
            is_noisy=False,
            is_quiet=True,
            has_clipping=False,
            recommended_enhancement="none",
        )

    rms = float(np.sqrt(np.mean(samples**2) + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))
    peak = float(np.max(np.abs(samples)))
    peak_dbfs = float(20.0 * np.log10(peak + 1e-12))
    clipped = int(np.sum(np.abs(samples) >= 0.99))
    clip_ratio = float(clipped) / float(n)

    hop = max(1, int(0.02 * sr))
    trimmed = n // hop
    if trimmed >= 5:
        frames = samples[: trimmed * hop].reshape(trimmed, hop)
        frame_rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
        noise_val = float(np.percentile(frame_rms, 15))
        speech_val = float(np.percentile(frame_rms, 85))
    else:
        noise_val = rms
        speech_val = rms

    noise_db = float(20.0 * np.log10(noise_val + 1e-12))
    speech_db = float(20.0 * np.log10(speech_val + 1e-12))
    est_snr = max(0.0, speech_db - noise_db)

    is_noisy = est_snr < 16.0
    # Normal conversational reels (-29 to -24 dBFS) degrade under dynamic loudnorm attack compression;
    # reserve auto loudnorm for genuinely quiet recordings (< -30 dBFS).
    is_quiet = rms_dbfs < -30.0
    has_clipping = clipped > 0 or peak_dbfs > -0.2

    if is_noisy:
        rec = "denoise_and_norm"
    elif is_quiet:
        rec = "loudnorm"
    else:
        rec = "none"

    return AudioQualityReport(
        duration_sec=dur,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clipped_samples=clipped,
        clipping_ratio=clip_ratio,
        noise_floor_dbfs=noise_db,
        speech_level_dbfs=speech_db,
        estimated_snr_db=est_snr,
        is_noisy=is_noisy,
        is_quiet=is_quiet,
        has_clipping=has_clipping,
        recommended_enhancement=rec,
    )


def enhance_audio_wav(
    wav_path: Path,
    *,
    mode: str = "auto",
    cache_dir: Path | None = None,
) -> tuple[Path, AudioQualityReport, str]:
    """Create a separate optional enhanced WAV while keeping the raw WAV untouched.

    Modes:
    - "off": always use raw audio
    - "auto": apply loudness normalization on quiet recordings; apply RNNoise only when noisy (SNR < 16 dB)
    - "enhance": apply RNNoise + gentle highpass + EBU R128 loudnorm into separate cached WAV
    """
    report = analyze_audio_quality(wav_path)
    normalized_mode = (mode or "auto").strip().lower()
    if normalized_mode == "off" or (normalized_mode == "auto" and report.recommended_enhancement == "none"):
        report.applied_enhancement = "none"
        return wav_path, report, "none"

    target_cache = cache_dir or wav_path.parent
    target_cache.mkdir(parents=True, exist_ok=True)
    strategy = report.recommended_enhancement if normalized_mode == "auto" else "denoise_and_norm"
    out_wav = target_cache / f"{wav_path.stem}_{strategy}.wav"

    if out_wav.exists() and out_wav.stat().st_size > 44 and wav_duration(out_wav) > 0:
        report.applied_enhancement = strategy
        return out_wav, report, strategy

    tmp_out = target_cache / f"{wav_path.stem}_{strategy}.tmp.wav"
    try:
        if strategy == "loudnorm":
            cmd = [
                "ffmpeg", "-y", "-i", str(wav_path),
                "-af", "highpass=f=65,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(tmp_out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(res.stderr[-400:])
        else:
            # RNNoise preserves Marathi consonants cleanly vs aggressive FFT denoise
            rnn_tmp = target_cache / f"{wav_path.stem}_{strategy}.rnn.tmp.wav"
            try:
                from pyrnnoise import RNNoise

                denoiser = RNNoise(sample_rate=16000)
                for _ in denoiser.denoise_wav(str(wav_path), str(rnn_tmp)):
                    pass
                denoiser.reset()
                src_for_norm = rnn_tmp
            except Exception:
                src_for_norm = wav_path

            cmd = [
                "ffmpeg", "-y", "-i", str(src_for_norm),
                "-af", "highpass=f=70,loudnorm=I=-16:TP=-1.5:LRA=11",
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                str(tmp_out),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            rnn_tmp.unlink(missing_ok=True)
            if res.returncode != 0:
                raise RuntimeError(res.stderr[-400:])

        tmp_out.replace(out_wav)
        report.applied_enhancement = strategy
        return out_wav, report, strategy
    except Exception:
        tmp_out.unlink(missing_ok=True)
        report.applied_enhancement = "none_fallback"
        return wav_path, report, "none"


def chunk_speech_energy_active(
    wav_path: Path,
    start_sec: float,
    end_sec: float,
    *,
    noise_floor_dbfs: float = -48.0,
) -> bool:
    """Verify whether a time span contains real speech energy rather than true silence."""
    if end_sec <= start_sec + 0.05:
        return False
    try:
        with sf.SoundFile(str(wav_path)) as sf_obj:
            sr = sf_obj.samplerate
            s_idx = max(0, int(round(start_sec * sr)))
            e_idx = min(len(sf_obj), int(round(end_sec * sr)))
            if e_idx <= s_idx:
                return False
            sf_obj.seek(s_idx)
            arr = sf_obj.read(e_idx - s_idx, dtype="float32")
            if arr.ndim > 1:
                arr = np.mean(arr, axis=1)
        hop = max(1, int(0.02 * sr))
        trimmed = len(arr) // hop
        if trimmed < 2:
            return False
        frames = arr[: trimmed * hop].reshape(trimmed, hop)
        frame_db = 20.0 * np.log10(np.sqrt(np.mean(frames**2, axis=1) + 1e-12) + 1e-12)
        active_thresh = max(-42.0, noise_floor_dbfs + 7.5)
        active_ratio = float(np.mean(frame_db > active_thresh))
        return active_ratio >= 0.12
    except Exception:
        return False


def find_silence_split_points(
    wav_path: Path,
    total_duration: float,
    target_chunk_sec: float = 18.0,
) -> list[tuple[float, bool]]:
    """Return split boundaries [(timestamp, is_silence_boundary), ...] near target_chunk_sec."""
    if total_duration <= target_chunk_sec + 4.0:
        return [(0.0, True), (round(total_duration, 3), True)]

    cmd = [
        "ffmpeg",
        "-i",
        str(wav_path),
        "-af",
        "silencedetect=noise=-40dB:d=0.18",
        "-f",
        "null",
        "-",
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

    points: list[tuple[float, bool]] = [(0.0, True)]
    cursor = 0.0
    while total_duration - cursor > target_chunk_sec + 4.0:
        ideal = cursor + target_chunk_sec
        candidates = [m for m in mids if cursor + 6.0 <= m <= cursor + target_chunk_sec + 4.0]
        if candidates:
            chosen = min(candidates, key=lambda m: abs(m - ideal))
            points.append((round(chosen, 3), True))
        else:
            chosen = min(total_duration - 2.0, ideal)
            points.append((round(chosen, 3), False))
        cursor = chosen
    points.append((round(total_duration, 3), True))
    return points


def split_wav_into_chunks(
    wav_path: Path,
    total_duration: float,
    chunk_length_sec: int,
    work_dir: Path,
    overlap_sec: float = 0.75,
) -> list[AudioChunk]:
    """Split a long WAV file preferring silence boundaries, with overlap on non-silent cuts."""
    if chunk_length_sec <= 0 or total_duration <= chunk_length_sec + 4.0:
        return [
            AudioChunk(
                path=wav_path,
                offset_sec=0.0,
                duration_sec=total_duration,
                core_start_sec=0.0,
                core_end_sec=total_duration,
            )
        ]

    split_points = find_silence_split_points(wav_path, total_duration, float(chunk_length_sec))
    chunks: list[AudioChunk] = []
    n_seg = len(split_points) - 1
    for idx in range(n_seg):
        core_start, left_silent = split_points[idx]
        core_end, right_silent = split_points[idx + 1]

        # Always add a small context overlap at internal boundaries (larger 0.75s when cut mid-speech)
        left_pad = 0.0 if idx == 0 else (0.25 if left_silent else overlap_sec)
        right_pad = 0.0 if idx == n_seg - 1 else (0.25 if right_silent else overlap_sec)

        offset = max(0.0, round(core_start - left_pad, 3))
        end_t = min(total_duration, round(core_end + right_pad, 3))
        dur = max(0.1, round(end_t - offset, 3))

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
        chunks.append(
            AudioChunk(
                path=chunk_path,
                offset_sec=offset,
                duration_sec=actual_dur,
                core_start_sec=core_start,
                core_end_sec=core_end,
                has_left_overlap=left_pad > 0.0,
                has_right_overlap=right_pad > 0.0,
            )
        )
    return chunks


def _norm_overlap_word(text: str) -> str:
    return re.sub(r"[^\w\u0900-\u097F]", "", (text or "").lower())


def deduplicate_overlap_words(
    existing: list[WordTiming],
    incoming: list[WordTiming],
    boundary_sec: float,
    overlap_radius_sec: float = 1.0,
) -> list[WordTiming]:
    """Merge consecutive chunk word lists without dropping boundary words or duplicating overlap words."""
    if not existing:
        return list(incoming)
    if not incoming:
        return list(existing)

    # Split existing into before-overlap and tail-inside-overlap
    cut_lo = boundary_sec - overlap_radius_sec
    cut_hi = boundary_sec + overlap_radius_sec

    keep_prefix = [w for w in existing if w.end <= cut_lo]
    tail_a = [w for w in existing if w.end > cut_lo]
    head_b = [w for w in incoming if w.start < cut_hi]
    keep_suffix = [w for w in incoming if w.start >= cut_hi]

    if not tail_a or not head_b:
        # Filter obvious timestamp duplicates even without overlap text match
        last_end = existing[-1].end
        filtered_inc = [w for w in incoming if w.end > last_end - 0.05]
        return list(existing) + filtered_inc

    keys_a = [_norm_overlap_word(w.text) for w in tail_a]
    keys_b = [_norm_overlap_word(w.text) for w in head_b]
    matcher = SequenceMatcher(None, keys_a, keys_b, autojunk=False)
    best_block = max(matcher.get_matching_blocks(), key=lambda b: b.size)

    if best_block.size >= 1:
        # Take tokens from tail_a up to match midpoint (further from chunk A right edge)
        # and tokens from head_b starting at matching point
        mid_off = best_block.size // 2
        left_part = tail_a[: best_block.a + mid_off]
        right_part = head_b[best_block.b + mid_off :]
        return keep_prefix + left_part + right_part + keep_suffix

    # Fallback temporal stitch around core boundary
    left_keep = [w for w in tail_a if (w.start + w.end) / 2.0 <= boundary_sec]
    last_t = left_keep[-1].end if left_keep else (keep_prefix[-1].end if keep_prefix else boundary_sec)
    right_keep = [w for w in head_b if (w.start + w.end) / 2.0 > boundary_sec and w.end > last_t]
    return keep_prefix + left_keep + right_keep + keep_suffix


def cleanup_cache(max_files: int = 24, cache_dir: Path | None = None) -> None:
    """Keep extracted WAV cache bounded to avoid unbounded disk growth."""
    target_cache = cache_dir or CACHE_DIR
    files = sorted(target_cache.glob("*_16k*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    for stale in files[max_files:]:
        stale.unlink(missing_ok=True)
    for tmp in target_cache.glob("*.tmp.wav"):
        tmp.unlink(missing_ok=True)
