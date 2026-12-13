#!/usr/bin/env python3
"""
Generate Phase 0 test PGM (P5 binary) images and reference outputs.

Images created in tests/images/:
  - gradient_256x256.pgm
  - checkerboard_256x256.pgm
  - noisy_256x256.pgm
  - photo_real_512x512.pgm
  - odd_17x13.pgm
  - odd_15x11.pgm
  - odd_31x19.pgm
  - tiny_1x1.pgm
  - tiny_3x3.pgm

Reference outputs created in tests/ref/:
  - *_invert.pgm
"""

from pathlib import Path
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "tests" / "images"
REF_DIR = ROOT / "tests" / "ref"


def save_pgm_p5(path: Path, arr: np.ndarray) -> None:
    arr_u8 = np.ascontiguousarray(arr, dtype=np.uint8)
    height, width = arr_u8.shape
    header = f"P5\n{width} {height}\n255\n".encode("ascii")
    path.write_bytes(header + arr_u8.tobytes())


def make_gradient(width: int = 256, height: int = 256) -> np.ndarray:
    y = np.linspace(0, 255, height, dtype=np.float64)[:, None]
    x = np.linspace(0, 255, width, dtype=np.float64)[None, :]
    return np.clip(np.rint(0.5 * (x + y)), 0, 255).astype(np.uint8)


def make_checkerboard(width: int = 256, height: int = 256, tile: int = 16) -> np.ndarray:
    yy, xx = np.indices((height, width))
    board = ((yy // tile) + (xx // tile)) % 2
    return (board * 255).astype(np.uint8)


def make_noisy(width: int = 256, height: int = 256, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = make_gradient(width, height).astype(np.float64)
    gauss = rng.normal(0.0, 25.0, size=(height, width))
    img = np.clip(np.rint(base + gauss), 0, 255).astype(np.uint8)
    # Add ~3% salt-and-pepper impulses
    sp = rng.random(size=(height, width))
    img[sp < 0.015] = 0
    img[sp > 0.985] = 255
    return img


def make_real_photo(width: int = 512, height: int = 512) -> np.ndarray:
    try:
        import matplotlib
        sample_path = (
            Path(matplotlib.__file__).resolve().parent
            / "mpl-data"
            / "sample_data"
            / "grace_hopper.jpg"
        )
        if sample_path.exists():
            with Image.open(sample_path) as im:
                gray = im.convert("L")
                # Center-crop to square then resize to 512x512
                side = min(gray.size)
                left = (gray.width - side) // 2
                top = (gray.height - side) // 2
                cropped = gray.crop((left, top, left + side, top + side))
                resized = cropped.resize((width, height), Image.Resampling.LANCZOS)
                return np.asarray(resized, dtype=np.uint8)
    except Exception:
        pass

    # Deterministic photographic-like fallback if sample_data isn't available
    y, x = np.mgrid[0:height, 0:width]
    pattern = (
        128.0
        + 60.0 * np.sin(x / 29.0) * np.cos(y / 31.0)
        + 40.0 * np.sin((x + y) / 47.0)
    )
    return np.clip(np.rint(pattern), 0, 255).astype(np.uint8)


def make_odd_pattern(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((height, width))
    base = ((xx * 17 + yy * 31) % 256).astype(np.int32)
    jitter = rng.integers(-10, 11, size=(height, width))
    return np.clip(base + jitter, 0, 255).astype(np.uint8)


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    REF_DIR.mkdir(parents=True, exist_ok=True)

    images = {
        "gradient_256x256": make_gradient(256, 256),
        "checkerboard_256x256": make_checkerboard(256, 256, tile=16),
        "noisy_256x256": make_noisy(256, 256, seed=42),
        "photo_real_512x512": make_real_photo(512, 512),
        "odd_17x13": make_odd_pattern(17, 13, seed=101),
        "odd_15x11": make_odd_pattern(15, 11, seed=102),
        "odd_31x19": make_odd_pattern(31, 19, seed=103),
        "tiny_1x1": np.array([[137]], dtype=np.uint8),
        "tiny_3x3": np.array(
            [
                [10, 80, 200],
                [40, 150, 220],
                [0, 128, 255],
            ],
            dtype=np.uint8,
        ),
    }

    for name, arr in images.items():
        img_path = IMG_DIR / f"{name}.pgm"
        ref_path = REF_DIR / f"{name}_invert.pgm"
        save_pgm_p5(img_path, arr)
        save_pgm_p5(ref_path, (255 - arr).astype(np.uint8))
        h, w = arr.shape
        print(f"Generated {img_path.relative_to(ROOT)} ({w}x{h}, {img_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
