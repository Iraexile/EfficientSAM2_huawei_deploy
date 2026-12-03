"""Create sub-3-MB JPEG copies for visual inspection of large final PNGs."""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

LIMIT = 3 * 1024 * 1024


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: prepare_visual_previews.py OUTPUT_DIR PNG [PNG ...]")
    output_dir = Path(sys.argv[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:]:
        source = Path(name)
        if source.stat().st_size <= LIMIT:
            print(f"SKIP {source.name}: already below 3 MB")
            continue
        target = output_dir / f"{source.stem}.preview.jpg"
        with Image.open(source) as image:
            image = image.convert("RGB")
            scale = min(1.0, 2400 / image.width)
            if scale < 1.0:
                image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
            quality = 92
            while True:
                image.save(target, quality=quality, optimize=True, subsampling=0)
                if target.stat().st_size < LIMIT or quality <= 70:
                    break
                quality -= 4
        if target.stat().st_size >= LIMIT:
            raise RuntimeError(f"Preview remains too large: {target}")
        print(f"OK {target}: {target.stat().st_size} bytes")


if __name__ == "__main__":
    main()
