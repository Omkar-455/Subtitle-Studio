from __future__ import annotations

from typing import Any


def format_timestamp(seconds: float, separator: str = ",") -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{ms:03}"


def _normalized_cues(segments: list[dict[str, Any]]) -> list[tuple[float, float, str]]:
    """Return strictly non-overlapping, non-empty cues."""
    cues: list[tuple[float, float, str]] = []
    prev_end = 0.0
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        start = max(prev_end, float(seg.get("start", 0.0)))
        end = max(start + 0.05, float(seg.get("end", start + 1.0)))
        cues.append((start, end, text))
        prev_end = end
    return cues


def make_srt(segments: list[dict[str, Any]]) -> str:
    blocks = []
    for idx, (start, end, text) in enumerate(_normalized_cues(segments), 1):
        blocks.append(f"{idx}\n{format_timestamp(start, ',')} --> {format_timestamp(end, ',')}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def make_vtt(segments: list[dict[str, Any]]) -> str:
    # Format timestamps directly with '.' so commas inside dialogue text are preserved intact.
    blocks = []
    for start, end, text in _normalized_cues(segments):
        blocks.append(f"{format_timestamp(start, '.')} --> {format_timestamp(end, '.')}\n{text}")
    return "WEBVTT\n\n" + ("\n\n".join(blocks) + "\n" if blocks else "")


def make_ass(segments: list[dict[str, Any]]) -> str:
    header = (
        "[Script Info]\nScriptType: v4.00+\nPlayResX: 1920\nPlayResY: 1080\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Arial,54,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,0,0,1,3,1,2,80,80,70,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    def ass_time(value: float) -> str:
        cs = max(0, int(round(value * 100)))
        h, cs = divmod(cs, 360000)
        m, cs = divmod(cs, 6000)
        s, cs = divmod(cs, 100)
        return f"{h}:{m:02}:{s:02}.{cs:02}"

    lines = []
    for start, end, raw_text in _normalized_cues(segments):
        text = (
            raw_text.replace("\\", "\\\\")
            .replace("{", "\\{")
            .replace("}", "\\}")
            .replace("\n", "\\N")
        )
        lines.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{text}")
    return header + "\n".join(lines) + "\n"
