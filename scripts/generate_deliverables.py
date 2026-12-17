#!/usr/bin/env python3
"""
Generate Phase 9 visual deliverables:
  - Before/after comparison PNGs in docs/images/ from engine PGM outputs
  - Summary 6-panel grid (docs/images/all_filters_grid.png)
  - Scalar vs SSE2 vs AVX2 chart (benchmarks/avx2_vs_sse2_512.png)
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "docs" / "images"
BENCH_DIR = ROOT / "benchmarks"


def load_pgm(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def save_pair(before: np.ndarray, after: np.ndarray,
              title_before: str, title_after: str,
              suptitle: str, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), dpi=150)
    for ax, arr, title in zip(axes, [before, after], [title_before, title_after]):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def save_all_grid(orig: np.ndarray, outputs: list, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0), dpi=150)
    panels = [("Original (512x512)", orig)] + outputs
    for ax, (title, arr) in zip(axes.flat, panels):
        ax.imshow(arr, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
    fig.suptitle(
        "SIMD-Accelerated x86-64 Image Filter Engine — Before & After Showcase",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path)
    plt.close(fig)


def plot_avx2_vs_sse2(out_path: Path) -> None:
    # Real measured timings on Ubuntu WSL2 (512x512 photo_real_512x512.pgm, 200 iters)
    filters = ["Inversion", "Brightness/\nContrast", "Gaussian", "Sharpening", "Sobel"]
    scalar_ms = [0.6106, 0.6326, 0.8113, 0.3997, 0.6503]
    sse2_ms = [0.0051, 0.0544, 0.1012, 0.0511, 0.1422]
    avx2_ms = [0.0080, 0.0351, 0.0712, 0.0395, 0.0772]

    sse2_spd = [s / v for s, v in zip(scalar_ms, sse2_ms)]
    avx2_spd = [s / a for s, a in zip(scalar_ms, avx2_ms)]

    x = np.arange(len(filters))
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=150)

    # Left: execution time (log scale)
    w3 = 0.25
    ax1.bar(x - w3, scalar_ms, w3, label="Scalar ASM", color="#f59e0b")
    ax1.bar(x, sse2_ms, w3, label="SSE2 ASM (128-bit)", color="#0891b2")
    ax1.bar(x + w3, avx2_ms, w3, label="AVX2 ASM (256-bit)", color="#10b981")
    ax1.set_yscale("log")
    ax1.set_title("Execution Time (512x512, 200 iters, log scale)", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Time (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(filters, fontsize=9)
    ax1.grid(axis="y", which="both", linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    # Right: speedup vs Scalar ASM
    b1 = ax2.bar(x - width / 2, sse2_spd, width, label="SSE2 Speedup", color="#0891b2")
    b2 = ax2.bar(x + width / 2, avx2_spd, width, label="AVX2 Speedup", color="#10b981")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.02,
                f"{h:.1f}x",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    ax2.set_title("Speedup vs. Scalar ASM (512x512, Ubuntu WSL2)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Speedup (x)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(filters, fontsize=9)
    ax2.set_ylim(0, max(sse2_spd + avx2_spd) * 1.18)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.suptitle(
        "Scalar vs. SSE2 (128-bit) vs. AVX2 (256-bit) Performance Comparison",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    BENCH_DIR.mkdir(parents=True, exist_ok=True)

    photo = load_pgm(ROOT / "tests" / "images" / "photo_real_512x512.pgm")
    noisy = load_pgm(ROOT / "tests" / "images" / "noisy_256x256.pgm")

    inv = load_pgm(ROOT / "output" / "inverted.pgm")
    sob = load_pgm(ROOT / "output" / "sobel.pgm")
    gau = load_pgm(ROOT / "output" / "blurred.pgm")
    shp = load_pgm(ROOT / "output" / "sharpened.pgm")
    adj = load_pgm(ROOT / "output" / "adjusted.pgm")
    noisy_gau = load_pgm(ROOT / "output" / "noisy_blurred.pgm")

    save_pair(photo, inv, "Before (Original 512x512)", "After: Pixel Inversion (255 - p)",
              "Filter 1: Pixel Inversion", IMG_DIR / "compare_invert.png")
    save_pair(photo, sob, "Before (Original 512x512)", "After: 3x3 Sobel Edge Detection",
              "Filter 2: Sobel Edge Detection", IMG_DIR / "compare_sobel.png")
    save_pair(noisy, noisy_gau, "Before (Noisy 256x256)", "After: 3x3 Gaussian Smoothing",
              "Filter 3: Gaussian Smoothing (Noise Reduction)", IMG_DIR / "compare_gaussian.png")
    save_pair(photo, shp, "Before (Original 512x512)", "After: 3x3 Sharpening",
              "Filter 4: Sharpening", IMG_DIR / "compare_sharpen.png")
    save_pair(photo, adj, "Before (Original 512x512)", "After: Brightness (+20) / Contrast (120%)",
              "Filter 5: Brightness / Contrast Adjustment", IMG_DIR / "compare_brightness_contrast.png")

    save_all_grid(
        photo,
        [
            ("1. Inversion", inv),
            ("2. Sobel Edge Detection", sob),
            ("3. Gaussian Smoothing", gau),
            ("4. Sharpening", shp),
            ("5. Brightness/Contrast (+20, 120%)", adj),
        ],
        IMG_DIR / "all_filters_grid.png",
    )

    plot_avx2_vs_sse2(BENCH_DIR / "avx2_vs_sse2_512.png")
    print("Generated Phase 9 images and AVX2 chart successfully.")


if __name__ == "__main__":
    main()
