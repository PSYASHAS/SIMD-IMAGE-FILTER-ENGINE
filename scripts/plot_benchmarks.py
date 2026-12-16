#!/usr/bin/env python3
"""
Plot Phase 7 benchmark results from benchmarks/benchmark_results.csv.

Outputs:
  - benchmarks/speedup_per_filter.png
  - benchmarks/execution_time_comparison.png
"""

import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "benchmarks" / "benchmark_results.csv"


def load_rows(csv_path: Path):
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_speedups(rows, out_path: Path) -> None:
    sizes = list(dict.fromkeys(r["size"] for r in rows))
    filters = list(dict.fromkeys(r["filter"] for r in rows))
    lookup = {(r["size"], r["filter"]): r for r in rows}

    x = np.arange(len(filters))
    width = 0.25
    colors = ["#2563eb", "#0891b2", "#0f766e"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), dpi=150)

    specs = [
        ("speedup_vs_scalar_asm", "SSE2 SIMD ASM Speedup vs. Scalar ASM (Median)"),
        ("speedup_vs_scalar_c", "SSE2 SIMD ASM Speedup vs. Scalar C (-O2 -fno-tree-vectorize)"),
    ]

    for ax, (metric, title) in zip(axes, specs):
        for idx, sz in enumerate(sizes):
            vals = [float(lookup[(sz, flt)][metric]) for flt in filters]
            offset = (idx - (len(sizes) - 1) / 2.0) * width
            bars = ax.bar(x + offset, vals, width, label=sz, color=colors[idx % len(colors)])
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() * 1.03,
                    f"{v:.1f}x",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                    rotation=45 if v >= 10 else 0,
                )

        ax.axhline(1.0, color="#6b7280", linestyle="--", linewidth=0.9)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_ylabel("Speedup (x)")
        ax.set_xticks(x)
        ax.set_xticklabels(filters, rotation=15, ha="right", fontsize=9)
        ax.set_ylim(0, max(float(r[metric]) for r in rows) * 1.22)
        ax.grid(axis="y", linestyle=":", alpha=0.5)
        ax.legend(title="Image Size", fontsize=8.5)

    fig.suptitle(
        "SIMD-Accelerated x86-64 Image Filter Engine — Measured Speedup (25 runs, 5 warmups)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path)
    plt.close(fig)


def plot_times(rows, out_path: Path) -> None:
    sizes = list(dict.fromkeys(r["size"] for r in rows))
    filters = list(dict.fromkeys(r["filter"] for r in rows))
    lookup = {(r["size"], r["filter"]): r for r in rows}

    fig, axes = plt.subplots(1, len(sizes), figsize=(16, 5.4), dpi=150, sharey=False)
    if len(sizes) == 1:
        axes = [axes]

    impls = [
        ("scalar_c_ms", "Scalar C (-O2 no-vec)", "#64748b"),
        ("scalar_asm_ms", "Scalar ASM", "#f59e0b"),
        ("autovec_c_ms", "GCC AutoVec C (-O3)", "#8b5cf6"),
        ("simd_asm_ms", "SSE2 SIMD ASM", "#10b981"),
    ]
    x = np.arange(len(filters))
    width = 0.19

    for ax, sz in zip(axes, sizes):
        for idx, (col, label, color) in enumerate(impls):
            vals = [max(float(lookup[(sz, flt)][col]), 1e-4) for flt in filters]
            offset = (idx - (len(impls) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width, label=label, color=color)

        ax.set_yscale("log")
        ax.set_title(f"Image Size: {sz}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Median Execution Time (ms, log scale)")
        ax.set_xticks(x)
        ax.set_xticklabels(filters, rotation=18, ha="right", fontsize=8.5)
        ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.93), fontsize=9)
    fig.suptitle(
        "Median Execution Time Comparison Across Implementations",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    rows = load_rows(csv_path)
    out_dir = csv_path.parent
    speedup_png = out_dir / "speedup_per_filter.png"
    times_png = out_dir / "execution_time_comparison.png"

    plot_speedups(rows, speedup_png)
    plot_times(rows, times_png)
    print(f"Saved plots:\n  {speedup_png}\n  {times_png}")


if __name__ == "__main__":
    main()
