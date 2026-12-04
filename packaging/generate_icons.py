"""Generate crisp cross-platform Subtitle Studio 2.0 PNG, ICO, and ICNS icon assets using pure stdlib."""

from __future__ import annotations

import struct
import zlib
from pathlib import Path


ICONS_DIR = Path(__file__).resolve().parents[1] / "desktop" / "src-tauri" / "icons"


def _render_rgba(size: int) -> bytes:
    """Render a clean cobalt-blue rounded app badge with crisp white subtitle bar glyphs."""
    buf = bytearray(size * size * 4)
    radius = size * 0.22
    cx = (size - 1) / 2.0
    cy = (size - 1) / 2.0
    half = size / 2.0

    for y in range(size):
        dy = abs(y - cy) - (half - radius)
        for x in range(size):
            dx = abs(x - cx) - (half - radius)
            outside = (max(dx, 0.0) ** 2 + max(dy, 0.0) ** 2) ** 0.5 + min(max(dx, dy), 0.0) - radius
            alpha = max(0.0, min(1.0, 0.5 - outside))
            if alpha <= 0.0:
                continue

            # Cobalt blue vertical subtle gradient (#2563EB -> #1D4ED8)
            t = y / max(1, size - 1)
            r = round(37 + (29 - 37) * t)
            g = round(99 + (78 - 99) * t)
            b = round(235 + (216 - 235) * t)

            nx = x / size
            ny = y / size
            # Top frame rectangle outline (screen)
            in_frame = (0.20 <= nx <= 0.80) and (0.22 <= ny <= 0.78)
            on_border = in_frame and (nx < 0.27 or nx > 0.73 or ny < 0.29 or ny > 0.71)
            # Two crisp subtitle bars inside lower half of screen frame
            in_sub1 = (0.31 <= nx <= 0.69) and (0.48 <= ny <= 0.55)
            in_sub2 = (0.31 <= nx <= 0.56) and (0.60 <= ny <= 0.67)
            if on_border or in_sub1 or in_sub2:
                r, g, b = 255, 255, 255

            idx = (y * size + x) * 4
            buf[idx : idx + 4] = bytes((r, g, b, round(alpha * 255)))
    return bytes(buf)


def _encode_png(size: int, rgba: bytes) -> bytes:
    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = size * 4
    for y in range(size):
        raw_rows.append(0)
        raw_rows.extend(rgba[y * stride : (y + 1) * stride])

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=9)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _encode_ico(png_map: dict[int, bytes]) -> bytes:
    """Wrap PNG images cleanly into a multi-resolution Windows .ico container."""
    sizes = sorted(png_map.keys())
    header = struct.pack("<HHH", 0, 1, len(sizes))
    entries = bytearray()
    payload = bytearray()
    offset = 6 + 16 * len(sizes)
    for sz in sizes:
        data = png_map[sz]
        dim_byte = 0 if sz >= 256 else sz
        entries.extend(struct.pack("<BBBBHHII", dim_byte, dim_byte, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)
    return header + bytes(entries) + bytes(payload)


def _encode_icns(png_map: dict[int, bytes]) -> bytes:
    """Wrap PNG icons cleanly into an Apple .icns bundle (ic07=128, ic08=256, ic09=512)."""
    chunks = bytearray()
    mapping = [(b"ic07", 128), (b"ic08", 256), (b"ic09", 512)]
    for ostype, sz in mapping:
        data = png_map[sz]
        chunks.extend(ostype + struct.pack(">I", 8 + len(data)) + data)
    return b"icns" + struct.pack(">I", 8 + len(chunks)) + bytes(chunks)


def main() -> None:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    png_map = {sz: _encode_png(sz, _render_rgba(sz)) for sz in (16, 32, 48, 64, 128, 256, 512)}
    (ICONS_DIR / "32x32.png").write_bytes(png_map[32])
    (ICONS_DIR / "128x128.png").write_bytes(png_map[128])
    (ICONS_DIR / "128x128@2x.png").write_bytes(png_map[256])
    (ICONS_DIR / "icon.ico").write_bytes(_encode_ico({s: png_map[s] for s in (16, 32, 48, 64, 128, 256)}))
    (ICONS_DIR / "icon.icns").write_bytes(_encode_icns(png_map))
    print(f"Generated icons in {ICONS_DIR}")


if __name__ == "__main__":
    main()
