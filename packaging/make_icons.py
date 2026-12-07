"""Generate seekr's simple magnifier icons using only the Python standard library."""

import struct
import zlib
from pathlib import Path


def png(size: int) -> bytes:
    rows = bytearray()
    for y in range(size):
        rows.append(0)
        for x in range(size):
            u, v = x / size, y / size
            radius = ((u - .42) ** 2 + (v - .42) ** 2) ** .5
            ring = .20 <= radius <= .28
            handle = .60 <= u <= .85 and .60 <= v <= .85 and abs(u - v) <= .055
            rows.extend((30, 74, 158, 255 if ring or handle else 0))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(
            ">I", zlib.crc32(kind + data) & 0xffffffff
        )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(bytes(rows)))
        + chunk(b"IEND", b"")
    )


def generate(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    image = png(256)
    (directory / "icon.png").write_bytes(image)
    (directory / "icon.ico").write_bytes(
        struct.pack("<HHH", 0, 1, 1)
        + struct.pack("<BBBBHHII", 0, 0, 0, 0, 1, 32, len(image), 22) + image
    )
    body = b"ic08" + struct.pack(">I", len(image) + 8) + image
    (directory / "icon.icns").write_bytes(b"icns" + struct.pack(">I", len(body) + 8) + body)


if __name__ == "__main__":
    generate(Path(__file__).resolve().parents[1] / "desktop/src-tauri/icons")
