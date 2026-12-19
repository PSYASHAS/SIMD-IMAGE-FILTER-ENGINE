#!/usr/bin/env python3
"""
Phase 18 Extended Benchmark Dashboard Plotter.

Reads the single unified CSV produced by:
    ./simd_filter --bench-phase18 benchmarks/phase18_extended.csv -w 5 -n 25

Generates:
  1. benchmarks/phase18_modes_speedup.png     (5 modes: time + speedup vs scalar)
  2. benchmarks/phase18_throughput.png        (Throughput in MP/s across modes & sizes)
  3. benchmarks/phase18_scalability.png       (Time, speedup vs ideal linear, CPU util %)
  4. benchmarks/phase18_crossover.png         (Small-image MT crossover vs guard threshold)
  5. benchmarks/phase18_pipeline_quality.png  (Fused vs unfused passes/time + PSNR/SSIM)
"""

import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = ROOT / "benchmarks" / "phase18_extended.csv"

MODE_ORDER = ["scalar", "sse2", "avx2", "mimd", "hybrid"]
MODE_LABELS = {
    "scalar": "Scalar ASM (1T)",
    "sse2": "SSE2 (1T)",
    "avx2": "AVX2 (1T)",
    "mimd": "MIMD Scalar",
    "hybrid": "Hybrid SIMD",
}
MODE_COLORS = {
    "scalar": "#64748b",
    "sse2": "#0ea5e9",
    "avx2": "#6366f1",
    "mimd": "#f59e0b",
    "hybrid": "#10b981",
}

FILTER_COLORS = {
    "Inversion": "#2563eb",
    "BrightnessContrast": "#0891b2",
    "Gaussian": "#10b981",
    "Sharpening": "#f59e0b",
    "Sobel": "#ef4444",
}


def load_rows(csv_path: Path):
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def by_section(rows, name):
    return [r for r in rows if r["section"] == name]


def plot_modes_speedup(rows, out_path: Path) -> None:
    mrows = by_section(rows, "modes")
    sizes = list(dict.fromkeys(r["size"] for r in mrows))
    filters = list(dict.fromkeys(r["filter"] for r in mrows))
    present_modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in mrows)]
    lookup = {(r["size"], r["filter"], r["mode"]): r for r in mrows}

    fig, axes = plt.subplots(2, len(sizes), figsize=(6.0 * len(sizes), 9.0), dpi=150)
    if len(sizes) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    x = np.arange(len(filters))
    width = 0.80 / max(len(present_modes), 1)

    for col, sz in enumerate(sizes):
        ax_t = axes[0, col]
        ax_s = axes[1, col]
        for idx, mode in enumerate(present_modes):
            offset = (idx - (len(present_modes) - 1) / 2.0) * width
            tvals = [
                max(float(lookup[(sz, flt, mode)]["median_ms"]), 1e-4)
                for flt in filters
            ]
            svals = [
                float(lookup[(sz, flt, mode)]["speedup_vs_scalar"])
                for flt in filters
            ]
            ax_t.bar(x + offset, tvals, width, label=MODE_LABELS[mode], color=MODE_COLORS[mode])
            bars = ax_s.bar(x + offset, svals, width, label=MODE_LABELS[mode], color=MODE_COLORS[mode])
            if mode == "hybrid":
                for bar, v in zip(bars, svals):
                    ax_s.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() * 1.03,
                        f"{v:.1f}x",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
                        fontweight="bold",
                    )

        ax_t.set_yscale("log")
        ax_t.set_title(f"{sz} — Execution Time (log ms)", fontsize=10.5, fontweight="bold")
        ax_t.set_ylabel("Median Time (ms)" if col == 0 else "")
        ax_t.set_xticks(x)
        ax_t.set_xticklabels(filters, rotation=18, ha="right", fontsize=8.5)
        ax_t.grid(axis="y", which="both", linestyle=":", alpha=0.45)

        ax_s.axhline(1.0, color="#6b7280", linestyle="--", linewidth=0.9)
        ax_s.set_title(f"{sz} — Speedup vs Scalar ASM", fontsize=10.5, fontweight="bold")
        ax_s.set_ylabel("Speedup (x)" if col == 0 else "")
        ax_s.set_xticks(x)
        ax_s.set_xticklabels(filters, rotation=18, ha="right", fontsize=8.5)
        ax_s.grid(axis="y", linestyle=":", alpha=0.45)
        ymax = max(
            float(r["speedup_vs_scalar"]) for r in mrows if r["size"] == sz
        )
        ax_s.set_ylim(0, ymax * 1.20)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present_modes),
               bbox_to_anchor=(0.5, 0.945), fontsize=9)
    fig.suptitle(
        "Phase 18: Execution Time & Speedup Across Five Modes (Median of 25 Runs)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(out_path)
    plt.close(fig)


def plot_throughput(rows, out_path: Path) -> None:
    mrows = by_section(rows, "modes")
    sizes = list(dict.fromkeys(r["size"] for r in mrows))
    filters = list(dict.fromkeys(r["filter"] for r in mrows))
    present_modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in mrows)]
    lookup = {(r["size"], r["filter"], r["mode"]): r for r in mrows}

    fig, axes = plt.subplots(1, len(sizes), figsize=(6.0 * len(sizes), 5.2), dpi=150)
    if len(sizes) == 1:
        axes = [axes]

    x = np.arange(len(filters))
    width = 0.80 / max(len(present_modes), 1)

    for col, (ax, sz) in enumerate(zip(axes, sizes)):
        for idx, mode in enumerate(present_modes):
            offset = (idx - (len(present_modes) - 1) / 2.0) * width
            vals = [float(lookup[(sz, flt, mode)]["mp_per_sec"]) for flt in filters]
            bars = ax.bar(x + offset, vals, width, label=MODE_LABELS[mode], color=MODE_COLORS[mode])
            if mode == "hybrid":
                for bar, v in zip(bars, vals):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        bar.get_height() * 1.02,
                        f"{v / 1000.0:.1f}k" if v >= 1000.0 else f"{v:.0f}",
                        ha="center", va="bottom", fontsize=7.0, fontweight="bold",
                    )

        ax.set_title(f"Image Size: {sz}", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Throughput (Megapixels / sec)" if col == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels(filters, rotation=18, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(present_modes),
               bbox_to_anchor=(0.5, 0.915), fontsize=9)
    fig.suptitle(
        "Phase 18: Throughput (MP/s) Across Five Execution Modes",
        fontsize=13, fontweight="bold", y=0.975,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_path)
    plt.close(fig)


def plot_scalability(rows, out_path: Path) -> None:
    srows = by_section(rows, "scalability")
    filters = list(dict.fromkeys(r["filter"] for r in srows))
    threads = sorted({int(r["threads"]) for r in srows})
    size_label = srows[0]["size"] if srows else "4096x4096"
    lookup = {(r["filter"], int(r["threads"])): r for r in srows}

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=150)

    # Panel 1: Wall time vs threads
    ax = axes[0]
    for flt in filters:
        ys = [float(lookup[(flt, t)]["median_ms"]) for t in threads]
        ax.plot(threads, ys, marker="o", linewidth=2.0, label=flt,
                color=FILTER_COLORS.get(flt, "#334155"))
    ax.set_title(f"Wall Time vs Thread Count ({size_label})", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Median Time (ms)")
    ax.set_xticks(threads)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel 2: Speedup vs ideal linear
    ax = axes[1]
    ax.plot(threads, threads, linestyle="--", linewidth=1.6, color="#111827", label="Ideal Linear")
    for flt in filters:
        ys = [float(lookup[(flt, t)]["speedup_vs_1t"]) for t in threads]
        ax.plot(threads, ys, marker="o", linewidth=2.0, label=flt,
                color=FILTER_COLORS.get(flt, "#334155"))
    ax.set_title("Speedup vs Threads (Memory-Bandwidth Bound)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Threads")
    ax.set_ylabel("Speedup vs 1T SIMD (x)")
    ax.set_xticks(threads)
    ax.set_ylim(0, max(threads) * 1.08)
    ax.grid(True, linestyle=":", alpha=0.5)

    # Panel 3: CPU utilization (%)
    ax = axes[2]
    ax.plot(threads, [t * 100.0 for t in threads], linestyle="--", linewidth=1.4,
            color="#111827", label="100% × Threads")
    for flt in filters:
        ys = [float(lookup[(flt, t)]["cpu_util_pct"]) for t in threads]
        ax.plot(threads, ys, marker="s", linewidth=2.0, label=flt,
                color=FILTER_COLORS.get(flt, "#334155"))
    ax.set_title("CPU Utilization (Process CPU / Wall)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Threads")
    ax.set_ylabel("CPU Utilization (%)")
    ax.set_xticks(threads)
    ax.grid(True, linestyle=":", alpha=0.5)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, 0.915), fontsize=8.5)
    fig.suptitle(
        f"Phase 18: Thread Scalability & CPU Utilization (Hybrid SIMD, {size_label})",
        fontsize=13, fontweight="bold", y=0.975,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out_path)
    plt.close(fig)


def plot_crossover(rows, out_path: Path) -> None:
    crows = by_section(rows, "crossover")
    filters = list(dict.fromkeys(r["filter"] for r in crows))
    dims = sorted({int(r["width"]) for r in crows})
    lookup = {(r["filter"], int(r["width"]), r["mode"]): r for r in crows}

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=150)

    # Left: MT speedup over 1T SIMD vs image side length
    ax = axes[0]
    ax.axhline(1.0, color="#111827", linestyle="--", linewidth=1.2, label="Break-even (1.0x)")
    ax.axvline(256, color="#94a3b8", linestyle=":", linewidth=1.3, label="Old guard (256²)")
    ax.axvline(1024, color="#dc2626", linestyle="--", linewidth=1.5, label="Tuned guard (1024²)")
    for flt in filters:
        ys = [float(lookup[(flt, d, "mt_hybrid")]["speedup_vs_1t"]) for d in dims]
        ax.plot(dims, ys, marker="o", linewidth=2.0, label=flt,
                color=FILTER_COLORS.get(flt, "#334155"))
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([f"{d}" for d in dims], rotation=35, fontsize=8)
    ax.set_xlabel("Image Side Length (N for N×N)")
    ax.set_ylabel("Hybrid MT Speedup vs 1T SIMD (x)")
    ax.set_title("MT Speedup vs Image Size (Guard Disabled)", fontsize=10.5, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2)

    # Right: Sobel 1T vs MT wall time
    ax = axes[1]
    focus_flt = "Sobel" if "Sobel" in filters else filters[0]
    t1 = [float(lookup[(focus_flt, d, "1t_simd")]["median_ms"]) for d in dims]
    tm = [float(lookup[(focus_flt, d, "mt_hybrid")]["median_ms"]) for d in dims]
    ax.plot(dims, t1, marker="o", linewidth=2.0, color="#6366f1", label=f"{focus_flt} 1T SIMD")
    ax.plot(dims, tm, marker="s", linewidth=2.0, color="#10b981", label=f"{focus_flt} Hybrid MT")
    ax.axvline(256, color="#94a3b8", linestyle=":", linewidth=1.3, label="Old guard (256²)")
    ax.axvline(1024, color="#dc2626", linestyle="--", linewidth=1.5, label="Tuned guard (1024²)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(dims)
    ax.set_xticklabels([f"{d}" for d in dims], rotation=35, fontsize=8)
    ax.set_xlabel("Image Side Length (N for N×N)")
    ax.set_ylabel("Median Wall Time (ms, log scale)")
    ax.set_title(f"{focus_flt}: 1T vs MT Crossover Time", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Phase 18: Small-Image Multithreading Crossover Analysis",
        fontsize=13, fontweight="bold", y=0.975,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path)
    plt.close(fig)


def plot_pipeline_quality(rows, out_path: Path) -> None:
    prows = by_section(rows, "pipeline")
    qrows = by_section(rows, "quality")

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), dpi=150)

    # Top-left: Pipeline wall time (unfused vs fused)
    ax = axes[0, 0]
    labels = []
    unf_t = []
    fus_t = []
    unf_p = []
    fus_p = []
    seen = list(dict.fromkeys((r["filter"], r["size"]) for r in prows))
    plookup = {(r["filter"], r["size"], r["mode"]): r for r in prows}
    for pname, sz in seen:
        ru = plookup[(pname, sz, "unfused")]
        rf = plookup[(pname, sz, "fused")]
        short = "PE" if pname == "photo-enhance" else "G+BC"
        labels.append(f"{short}\n{sz}")
        unf_t.append(float(ru["median_ms"]))
        fus_t.append(float(rf["median_ms"]))
        unf_p.append(int(ru["memory_rw_passes"]))
        fus_p.append(int(rf["memory_rw_passes"]))

    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, unf_t, w, label="Unfused (ping-pong)", color="#f59e0b")
    bars_f = ax.bar(x + w / 2, fus_t, w, label="Fused (--fuse)", color="#10b981")
    for idx, bar in enumerate(bars_f):
        spd = unf_t[idx] / fus_t[idx] if fus_t[idx] > 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.04,
                f"{spd:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Median Time (ms, log scale)")
    ax.set_title("Pipeline: Unfused vs Fused Execution Time", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5)

    # Top-right: Memory R/W passes
    ax = axes[0, 1]
    pipe_names = list(dict.fromkeys(r["filter"] for r in prows))
    xp = np.arange(len(pipe_names))
    pu = [int(next(r["memory_rw_passes"] for r in prows if r["filter"] == p and r["mode"] == "unfused")) for p in pipe_names]
    pf = [int(next(r["memory_rw_passes"] for r in prows if r["filter"] == p and r["mode"] == "fused")) for p in pipe_names]
    b1 = ax.bar(xp - w / 2, pu, w, label="Unfused R/W Passes", color="#ef4444")
    b2 = ax.bar(xp + w / 2, pf, w, label="Fused R/W Passes", color="#10b981")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.15,
                f"{int(b.get_height())}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels(pipe_names, fontsize=9.5)
    ax.set_ylabel("Full-Image Memory R/W Passes")
    ax.set_ylim(0, max(pu) * 1.25)
    ax.set_title("Pipeline Fusion: Memory Pass Reduction", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5)

    # Bottom-left: Phase 17 PSNR before vs after (exclude inf clean row)
    ax = axes[1, 0]
    q_fin = [r for r in qrows if r["psnr_pre_db"] != "inf" and r["psnr_post_db"] != "inf"]
    qnames = [r["filter"] for r in q_fin]
    p_pre = [float(r["psnr_pre_db"]) for r in q_fin]
    p_post = [float(r["psnr_post_db"]) for r in q_fin]
    xq = np.arange(len(qnames))
    ax.bar(xq - w / 2, p_pre, w, label="Before --auto", color="#94a3b8")
    ax.bar(xq + w / 2, p_post, w, label="After --auto", color="#2563eb")
    ax.set_xticks(xq)
    ax.set_xticklabels(qnames, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("PSNR (dB)")
    ax.set_title("Quality (Phase 17): PSNR Before vs After --auto", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5)

    # Bottom-right: Phase 17 SSIM before vs after (all rows including Clean)
    ax = axes[1, 1]
    qnames_all = [r["filter"] for r in qrows]
    s_pre = [float(r["ssim_pre"]) for r in qrows]
    s_post = [float(r["ssim_post"]) for r in qrows]
    xqa = np.arange(len(qnames_all))
    ax.bar(xqa - w / 2, s_pre, w, label="Before --auto", color="#94a3b8")
    ax.bar(xqa + w / 2, s_post, w, label="After --auto", color="#10b981")
    ax.set_xticks(xqa)
    ax.set_xticklabels(qnames_all, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("SSIM (0..1)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Quality (Phase 17): SSIM Before vs After --auto", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8.5)

    fig.suptitle(
        "Phase 18: Pipeline Fusion Efficiency & Adaptive Quality Metrics (PSNR / SSIM)",
        fontsize=13, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.945])
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV
    if not csv_path.exists():
        raise SystemExit(f"CSV file not found: {csv_path}")

    rows = load_rows(csv_path)
    out_dir = csv_path.parent
    outputs = [
        ("phase18_modes_speedup.png", plot_modes_speedup),
        ("phase18_throughput.png", plot_throughput),
        ("phase18_scalability.png", plot_scalability),
        ("phase18_crossover.png", plot_crossover),
        ("phase18_pipeline_quality.png", plot_pipeline_quality),
    ]
    print(f"Loaded {len(rows)} rows from {csv_path}")
    for fname, fn in outputs:
        target = out_dir / fname
        fn(rows, target)
        print(f"Saved: {target}")


if __name__ == "__main__":
    main()
