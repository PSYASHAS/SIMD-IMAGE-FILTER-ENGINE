#!/usr/bin/env python3
"""
Generate Phase 20 before/after comparison images for every --auto case.

Usage:
  python scripts/generate_phase20_assets.py --prep   # write degraded PGMs (matching src/quality.c)
  python scripts/generate_phase20_assets.py --plot   # render PNG comparisons after WSL2 --auto runs
"""

import csv
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
BASE_PGM = ROOT / "tests" / "images" / "photo_real_512x512.pgm"
TMP_DIR = ROOT / "output" / "_phase20"
OUT_IMG_DIR = ROOT / "docs" / "images"
CSV_PATH = ROOT / "benchmarks" / "phase18_extended.csv"

CASES = [
    ("clean",       "Clean (original)",  "Clean (Original)"),
    ("dark",        "Dark (-65)",        "Dark (-65)"),
    ("bright",      "Bright (+90)",      "Bright (+90)"),
    ("lowcontrast", "LowContrast (45%)", "Low Contrast (45%)"),
    ("blurred",     "Blurred (Gauss)",   "Blurred (Gaussian)"),
    ("noisy",       "Noisy (+/-28)",     "Noisy (±28)"),
    ("noisy_dark",  "Noisy+Dark",        "Noisy (±35) + Dark (-65)"),
]


def load_pgm(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    idx = 0
    tokens = []
    n = len(raw)
    while len(tokens) < 4 and idx < n:
        while idx < n and raw[idx] in b" \t\r\n":
            idx += 1
        if idx < n and raw[idx:idx + 1] == b"#":
            while idx < n and raw[idx:idx + 1] != b"\n":
                idx += 1
            continue
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n#":
            idx += 1
        if idx > start:
            tokens.append(raw[start:idx].decode("ascii"))
    if len(tokens) != 4 or tokens[0] != "P5" or int(tokens[3]) != 255:
        raise ValueError(f"Unsupported PGM: {path}")
    w, h = int(tokens[1]), int(tokens[2])
    # skip single whitespace byte after maxval
    if idx < n and raw[idx] in b" \t\r\n":
        idx += 1
    data = np.frombuffer(raw, dtype=np.uint8, count=w * h, offset=idx)
    return data.reshape((h, w)).copy()


def save_pgm(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = img.shape
    header = f"P5\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + img.astype(np.uint8).tobytes())


def apply_bc(img: np.ndarray, brightness: int, contrast_pct: int) -> np.ndarray:
    x = img.astype(np.int32)
    y = ((x - 128) * contrast_pct) // 100 + 128 + brightness
    return np.clip(y, 0, 255).astype(np.uint8)


def apply_gauss(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    a = img.astype(np.int32)
    s = (
        a[:-2, :-2] + 2 * a[:-2, 1:-1] + a[:-2, 2:]
        + 2 * a[1:-1, :-2] + 4 * a[1:-1, 1:-1] + 2 * a[1:-1, 2:]
        + a[2:, :-2] + 2 * a[2:, 1:-1] + a[2:, 2:]
    )
    out[1:-1, 1:-1] = (s >> 4).astype(np.uint8)
    return out


def add_det_noise(img: np.ndarray, amp: int) -> np.ndarray:
    """Exact match to add_det_noise() in src/quality.c."""
    h, w = img.shape
    ys, xs = np.meshgrid(np.arange(h, dtype=np.uint32), np.arange(w, dtype=np.uint32), indexing="ij")
    hv = (xs * np.uint32(73856093)) ^ (ys * np.uint32(19349663))
    hv ^= hv >> np.uint32(13)
    hv = (hv * np.uint32(1274126177)) & np.uint32(0xFFFFFFFF)
    hv ^= hv >> np.uint32(16)
    mod = np.uint32(2 * amp + 1)
    n = (hv % mod).astype(np.int32) - amp
    return np.clip(img.astype(np.int32) + n, 0, 255).astype(np.uint8)


def prep_images() -> None:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    clean = load_pgm(BASE_PGM)

    dark = apply_bc(clean, -65, 100)
    bright = apply_bc(clean, +90, 100)
    lowc = apply_bc(clean, +40, 45)
    blurred = apply_gauss(clean)
    noisy = add_det_noise(clean, 28)
    noisy_dark = apply_bc(add_det_noise(clean, 35), -65, 100)

    imgs = {
        "clean": clean,
        "dark": dark,
        "bright": bright,
        "lowcontrast": lowc,
        "blurred": blurred,
        "noisy": noisy,
        "noisy_dark": noisy_dark,
    }
    for slug, arr in imgs.items():
        save_pgm(TMP_DIR / f"in_{slug}.pgm", arr)

    # Save dark and noisy demo PGMs in tests/images/ so scripts/demo.sh is self-contained
    save_pgm(ROOT / "tests" / "images" / "demo_dark_512x512.pgm", dark)
    save_pgm(ROOT / "tests" / "images" / "demo_noisy_512x512.pgm", noisy)
    print(f"Prepared {len(imgs)} degraded PGMs in {TMP_DIR} plus demo_dark & demo_noisy in tests/images/.")


def load_quality_lookup():
    lookup = {}
    if not CSV_PATH.exists():
        return lookup
    with CSV_PATH.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["section"] == "quality":
                lookup[r["filter"]] = r
    return lookup


def plot_comparisons() -> None:
    OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
    clean = load_pgm(BASE_PGM)
    ql = load_quality_lookup()

    # Individual 3-panel comparisons (Original | Degraded Input | Auto-Enhanced Output)
    for slug, csv_key, title in CASES:
        deg_p = TMP_DIR / f"in_{slug}.pgm"
        enh_p = TMP_DIR / f"out_{slug}.pgm"
        if not deg_p.exists() or not enh_p.exists():
            raise FileNotFoundError(f"Missing {deg_p} or {enh_p}; run WSL2 --auto first.")
        deg = load_pgm(deg_p)
        enh = load_pgm(enh_p)
        qr = ql.get(csv_key, {})
        stage = qr.get("notes", "auto")
        psnr_pre = qr.get("psnr_pre_db", "?")
        psnr_aft = qr.get("psnr_post_db", "?")
        ssim_pre = qr.get("ssim_pre", "?")
        ssim_aft = qr.get("ssim_post", "?")

        fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), dpi=130)
        panels = [
            (clean, "Original Clean"),
            (deg, f"Input ({title})\nPSNR={psnr_pre} dB | SSIM={ssim_pre}"),
            (enh, f"After --auto ({stage})\nPSNR={psnr_aft} dB | SSIM={ssim_aft}"),
        ]
        for ax, (im, cap) in zip(axes, panels):
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_title(cap, fontsize=9.0, fontweight="bold")
            ax.axis("off")

        fig.suptitle(f"Auto-Enhance Comparison — {title}", fontsize=11.5, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0, 0, 1, 0.92])
        out_p = OUT_IMG_DIR / f"auto_{slug}.png"
        fig.savefig(out_p)
        plt.close(fig)
        print(f"Saved: {out_p}")

    # Combined 7-row before/after overview grid
    fig, axes = plt.subplots(len(CASES), 2, figsize=(7.6, 21.5), dpi=115)
    for row, (slug, csv_key, title) in enumerate(CASES):
        deg = load_pgm(TMP_DIR / f"in_{slug}.pgm")
        enh = load_pgm(TMP_DIR / f"out_{slug}.pgm")
        qr = ql.get(csv_key, {})
        stage = qr.get("notes", "auto")
        psnr_pre = qr.get("psnr_pre_db", "?")
        psnr_aft = qr.get("psnr_post_db", "?")
        ssim_pre = qr.get("ssim_pre", "?")
        ssim_aft = qr.get("ssim_post", "?")

        axes[row, 0].imshow(deg, cmap="gray", vmin=0, vmax=255)
        axes[row, 0].set_title(f"{title} — Before\nPSNR={psnr_pre} dB | SSIM={ssim_pre}", fontsize=8.5, fontweight="bold")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(enh, cmap="gray", vmin=0, vmax=255)
        axes[row, 1].set_title(f"After --auto ({stage})\nPSNR={psnr_aft} dB | SSIM={ssim_aft}", fontsize=8.5, fontweight="bold")
        axes[row, 1].axis("off")

    fig.suptitle("Phase 20: All Auto-Enhance Test Cases (Before vs After)", fontsize=12.5, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0, 0, 1, 0.988])
    grid_p = OUT_IMG_DIR / "auto_enhance_grid.png"
    fig.savefig(grid_p)
    plt.close(fig)
    print(f"Saved: {grid_p}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "--prep"
    if mode == "--prep":
        prep_images()
    elif mode == "--plot":
        plot_comparisons()
    else:
        raise SystemExit("Usage: generate_phase20_assets.py [--prep | --plot]")
