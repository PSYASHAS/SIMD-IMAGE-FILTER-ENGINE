#!/usr/bin/env python3
"""
Generate the 8-slide Final ADLD&CO EL PowerPoint presentation reflecting all
Phases 0-20 (Hybrid SIMD+MIMD, AVX2 dispatch, Pipeline Fusion, Adaptive Layer,
PSNR/SSIM Quality, Phase 18 Dashboard, and Auto-Enhance Before/After Images).

Usage:
    python scripts/generate_final_ppt.py
Output:
    docs/SIMD_Image_Filter_Engine_Final.pptx
"""

from pathlib import Path
import sys
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import generate_ppt as gp  # reuse RVCE template styling helpers

REPO_ROOT = SCRIPT_DIR.parent
OUTPUT_PPTX = REPO_ROOT / "docs" / "SIMD_Image_Filter_Engine_Final.pptx"
BENCH_DIR = REPO_ROOT / "benchmarks"
DOC_IMG_DIR = REPO_ROOT / "docs" / "images"

TEAL = RGBColor(0x0F, 0x76, 0x6E)
SLATE = RGBColor(0x33, 0x41, 0x55)
SOFT_BG = RGBColor(0xF1, 0xF5, 0xF9)


def add_bullets(slide, left, top, width, height, items, size_pt=12.5, space_after=6):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Emu(70000)
    tf.margin_top = tf.margin_bottom = Emu(40000)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        gp.configure_bullet(p, enabled=True, mar_l=240000, indent=-150000, spc_aft_pts=space_after * 100)
        if lead:
            r1 = p.add_run()
            r1.text = lead + " "
            gp.set_run_font(r1, size_pt, bold=True, color=gp.NAVY)
        r2 = p.add_run()
        r2.text = body
        gp.set_run_font(r2, size_pt, bold=False, color=SLATE)
    return box


def add_card(slide, left, top, width, height, title, body, fill=gp.LIGHT_BLUE, border=gp.BORDER_BLUE, title_color=gp.NAVY):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = border
    shp.line.width = Emu(12700)
    gp.clear_shadow(shp)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Emu(80000)
    tf.margin_top = tf.margin_bottom = Emu(40000)
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.space_after = Pt(2)
    r0 = p0.add_run()
    r0.text = title
    gp.set_run_font(r0, 10.5, bold=True, color=title_color)
    if body:
        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = body
        gp.set_run_font(r1, 8.8, bold=False, color=SLATE)
    return shp


def add_arrow(slide, left, top, width, height):
    shp = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = gp.CRIMSON
    shp.line.fill.background()
    gp.clear_shadow(shp)
    return shp


def add_caption(slide, left, top, width, height, text, size_pt=9.5, color=SLATE, bold=False, align=PP_ALIGN.CENTER):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    gp.set_run_font(r, size_pt, bold=bold, color=color)
    return box


def new_slide(prs, num, title_text):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    gp.add_chrome(slide, num)
    gp.add_title(slide, [title_text], 2.50, 0.22, 10.30, 0.72, 24.0)
    return slide


def build_deck():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.50)

    # ---- Slide 1: Title Slide (RVCE format) ----
    s1 = prs.slides.add_slide(prs.slide_layouts[6])
    gp.add_chrome(s1, 1)
    pic = s1.shapes.add_picture(str(gp.CAMPUS_PATH), Inches(8.15), Inches(1.48), Inches(4.65), Inches(4.75))
    gp.round_picture_corners(pic, 8000)

    gp.add_title(s1, ["SIMD-Accelerated Hybrid x86-64", "Image Filter Engine"], 0.65, 1.35, 7.25, 1.40, 30.0)
    gp.add_rounded_banner(
        s1, 0.75, 2.95, 6.85, 0.90,
        ["ADLD&CO Experiential Learning — Final Presentation", "Phases 0–20: SIMD + MIMD + Fusion + Adaptive Layer"],
        14.0,
    )
    meta = s1.shapes.add_textbox(Inches(0.82), Inches(4.15), Inches(6.90), Inches(2.20))
    mtf = meta.text_frame
    mtf.word_wrap = True
    rows = [
        ("Department:", "Computer Science & Engineering, RVCE"),
        ("Team Members:", "P S Yashas (1RV25CS118)  |  Nishan Jain B (1RV25CS114)"),
        ("", "Prakhyath L (1RV25CS126)"),
        ("Platform:", "x86-64 NASM (SSE2 + AVX2) & C11 + POSIX Threads"),
        ("Repository:", "github.com/PSYASHAS/SIMD-IMAGE-FILTER-ENGINE"),
    ]
    for idx, (k, v) in enumerate(rows):
        p = mtf.paragraphs[0] if idx == 0 else mtf.add_paragraph()
        p.space_after = Pt(5)
        if k:
            rk = p.add_run()
            rk.text = k + " "
            gp.set_run_font(rk, 12.5, bold=True, color=gp.NAVY)
        rv = p.add_run()
        rv.text = v
        gp.set_run_font(rv, 12.5, bold=False, color=SLATE)

    # ---- Slide 2: Abstract, Objectives & Contribution Scope ----
    s2 = new_slide(prs, 2, "Abstract, Objectives & Contribution Scope")
    add_bullets(s2, 0.65, 1.25, 12.0, 3.65, [
        ("End-to-End Engine:", "Hybrid x86-64 NASM + C11 PGM (P5) engine executing Inversion, Sobel, Gaussian, Sharpening, and Brightness/Contrast across C ref, Scalar ASM, SSE2, AVX2, MIMD, and Hybrid modes."),
        ("Adaptive Architecture:", "Image -> Analyser (mean, contrast, noise, sharpness) -> Decision Layer (noise guard) -> Fused Pipeline -> Thread Splitter -> Per-Thread SIMD -> Merged Output."),
        ("Performance Engineering:", "Runtime CPUID/OSXSAVE/XGETBV dispatch, vzeroupper hygiene, persistent pthread pool (_Alignas(64) slots), 4-row-aligned bands, and 8 -> 2 memory-pass pipeline fusion."),
        ("Rigorous Verification:", "Byte-exact equivalence (MaxDiff=0, MSE=0, PSNR=inf dB, SSIM=1.0000), isolated ThreadSanitizer (0 races), CLI/menu error guards, and 25-run median benchmarking."),
    ], size_pt=13.0, space_after=8)

    add_card(
        s2, 0.75, 5.15, 11.83, 1.35,
        "EXPLICIT CONTRIBUTION SCOPE",
        "This project's contribution is systems and performance engineering plus an adaptive orchestration layer built on well-established image-processing algorithms (3x3 Sobel, Gaussian, Laplacian/sharpen kernels, linear tone scaling, MSE/PSNR, and SSIM) — NOT new image-processing algorithms.",
        fill=RGBColor(0xFE, 0xF2, 0xF2), border=gp.CRIMSON, title_color=gp.CRIMSON,
    )

    # ---- Slide 3: System Architecture & Hybrid Parallelism ----
    s3 = new_slide(prs, 3, "System Architecture & Hybrid Parallelism (MIMD x AVX2)")
    add_caption(s3, 0.60, 1.15, 12.1, 0.32, "Adaptive Processing Pipeline", 12.0, gp.NAVY, bold=True, align=PP_ALIGN.LEFT)

    stages = [
        ("Input\nImage", "PGM P5\n16B aligned"),
        ("Analyser", "SIMD+MT\n4 metrics"),
        ("Decision\nLayer", "Rules +\nnoise guard"),
        ("Fused\nPipeline", "LUT / reg /\n3-row L1"),
        ("Thread\nSplitter", "Pthread pool\n4-row align"),
        ("Per-Thread\nSIMD", "AVX2 / SSE2\n/ Scalar"),
        ("Merged\nOutput", "Disjoint dst\n+ metrics"),
    ]
    cw, aw = 1.48, 0.25
    sx = 0.62
    for i, (t, b) in enumerate(stages):
        add_card(s3, sx, 1.55, cw, 1.12, t, b, fill=gp.LIGHT_BLUE if i < 5 else RGBColor(0xEC, 0xFD, 0xF5),
                 border=gp.BORDER_BLUE if i < 5 else TEAL, title_color=gp.NAVY if i < 5 else TEAL)
        if i < len(stages) - 1:
            add_arrow(s3, sx + cw + 0.03, 1.98, aw - 0.06, 0.26)
        sx += cw + aw

    add_caption(s3, 0.60, 3.05, 12.1, 0.32, "Hybrid Parallelism: Persistent Pthreads Each Executing 256-bit AVX2", 12.0, gp.NAVY, bold=True, align=PP_ALIGN.LEFT)
    add_card(s3, 0.65, 3.48, 2.55, 2.85, "Read-Only src",
             "16B-aligned PGM\n\nHalo rows y-1, y+1\nread safely with\nZERO halo copy\n\nGuard: >= 1024x1024\n(1,048,576 px)",
             fill=SOFT_BG, border=SLATE, title_color=gp.NAVY)
    add_arrow(s3, 3.28, 4.76, 0.36, 0.28)
    for idx, label in enumerate(["Thread 0: rows [0..y1)", "Thread 1: rows [y1..y2)", "Thread 2: rows [y2..y3)", "Thread T-1: rows [yT-1..h)"]):
        add_card(
            s3, 3.74, 3.48 + idx * 0.74, 5.45, 0.63,
            f"{label}  ->  AVX2 YMM (32 px/iter) + scalar tail",
            "_Alignas(64) slot  |  Disjoint dst rows  |  vzeroupper on exit",
            fill=RGBColor(0xEC, 0xFD, 0xF5), border=TEAL, title_color=TEAL,
        )
    add_arrow(s3, 9.28, 4.76, 0.36, 0.28)
    add_card(s3, 9.74, 3.48, 2.95, 2.85, "Barrier & Output",
             "pthread_cond_wait\nzero per-call spawn\n\nTSan verified:\n0 data races\n\nDisjoint writes\n-> Merged PGM",
             fill=gp.LIGHT_BLUE, border=gp.NAVY, title_color=gp.NAVY)

    # ---- Slide 4: Assembly, SIMD & Pipeline Fusion Engineering ----
    s4 = new_slide(prs, 4, "Key Engineering Techniques & Tuned Defaults")
    add_bullets(s4, 0.65, 1.22, 6.0, 5.20, [
        ("ABI & Register Discipline:", "System V AMD64 / Win64 row-range signature void f(src, dst, w, h, y_start, y_end) preserving rbx, rbp, r12-r15."),
        ("5 Hand-Tuned ASM Filters:", "Inversion (4x pxor, movdqa/movdqu), B/C (paddusb/psubusb + pmulhw), Sobel (psrldq + vpabsw), Gaussian (2x unroll), Sharpen (pmullw)."),
        ("Safe CPU Dispatch:", "CPUID + OSXSAVE + XGETBV verifies OS saves YMM state before selecting AVX2; falls back to SSE2 or Scalar ASM."),
        ("Pipeline Fusion (8 -> 2):", "Collapses pointwise chains to 1 LUT pass, Gaussian+B/C in registers, and photo-enhance via a 3-row rolling L1 buffer."),
        ("Tuned MT Guard:", "MT_DEFAULT_THRESHOLD updated from 256^2 to measured 1024^2 (1,048,576 px) crossover to eliminate pthread overhead on small images."),
    ], size_pt=12.0, space_after=8)

    # Compact summary table on right side
    tbl_shape = s4.shapes.add_table(6, 3, Inches(6.90), Inches(1.38), Inches(5.80), Inches(3.85))
    tbl = tbl_shape.table
    headers = ["Component", "Technique", "Measured Result"]
    data = [
        ["Inversion (512^2)", "AVX2 1T (4x unroll)", "41,577 MP/s (144.5x)"],
        ["Sobel (4096^2)", "Hybrid 12T AVX2", "4.52 ms (9.62x vs Scalar)"],
        ["photo-enhance", "Rolling L1 fusion", "8 -> 2 passes (2.36x @4K)"],
        ["gauss+bc", "Register-fused ASM", "4 -> 2 passes (1.62x @4K)"],
        ["All Variants", "Scalar/SSE2/AVX2/Fused", "MaxDiff=0, SSIM=1.0000"],
    ]
    for c, h in enumerate(headers):
        cell = tbl.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = gp.NAVY
        p = cell.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = h
        gp.set_run_font(r, 10.5, bold=True, color=gp.WHITE)
    for r_i, row in enumerate(data, start=1):
        for c_i, val in enumerate(row):
            cell = tbl.cell(r_i, c_i)
            cell.fill.solid()
            cell.fill.fore_color.rgb = gp.WHITE if r_i % 2 else SOFT_BG
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = val
            gp.set_run_font(r, 9.8, bold=(c_i == 0), color=SLATE if c_i > 0 else gp.NAVY)

    add_card(s4, 6.90, 5.48, 5.80, 0.90, "POSIX Threads (-pthread) vs OpenMP",
             "Chosen for explicit pool lifecycle, 64B cache-line slots, deterministic barrier sync, and clean TSan verification.",
             fill=SOFT_BG, border=gp.BORDER_BLUE, title_color=gp.NAVY)

    # ---- Slide 5: Phase 18 Benchmark Dashboard ----
    s5 = new_slide(prs, 5, "Extended Benchmark Dashboard & Scalability (25 Runs Median)")
    s5.shapes.add_picture(str(BENCH_DIR / "phase18_modes_speedup.png"), Inches(0.45), Inches(1.12), width=Inches(6.35))
    s5.shapes.add_picture(str(BENCH_DIR / "phase18_scalability.png"), Inches(6.88), Inches(1.48), width=Inches(6.05))
    add_caption(
        s5, 0.55, 5.95, 12.25, 0.85,
        "4096x4096 (16.78 MP, 12 logical cores WSL2): Thread scaling flattens well below ideal linear (Sobel 2.00x, Inversion 1.49x, Gaussian 1.37x, B/C & Sharpen 1.05x vs 1T AVX2) because low arithmetic-intensity filters saturate shared DRAM bandwidth while CPU utilization climbs to 544%-690%.",
        size_pt=10.5, color=SLATE, bold=False, align=PP_ALIGN.CENTER,
    )

    # ---- Slide 6: Pipeline Fusion, Crossover & Quality ----
    s6 = new_slide(prs, 6, "Pipeline Fusion, MT Crossover & Quality Equivalence")
    s6.shapes.add_picture(str(BENCH_DIR / "phase18_pipeline_quality.png"), Inches(0.42), Inches(1.12), width=Inches(6.38))
    s6.shapes.add_picture(str(BENCH_DIR / "phase18_crossover.png"), Inches(6.92), Inches(1.62), width=Inches(6.00))
    add_caption(
        s6, 0.55, 5.88, 12.25, 0.90,
        "Left: Fused photo-enhance cuts full-image DRAM R/W passes 8 -> 2 (2.72x @512^2, 2.36x @4096^2) with exact MSE=0.000 / PSNR=inf dB / SSIM=1.0000.\nRight: 1T AVX2 beats 12T Hybrid below ~1024x1024 (Sobel 0.98x at 1024^2), validating the tuned MT_DEFAULT_THRESHOLD guard.",
        size_pt=10.2, color=SLATE, align=PP_ALIGN.CENTER,
    )

    # ---- Slide 7: Auto-Enhance Before / After ----
    s7 = new_slide(prs, 7, "Auto-Enhance Results: Measured Before vs After")
    imgs = [
        ("auto_dark.png",       0.45, 1.25),
        ("auto_noisy.png",      6.78, 1.25),
        ("auto_noisy_dark.png", 0.45, 3.85),
        ("auto_blurred.png",    6.78, 3.85),
    ]
    for fname, lx, ty in imgs:
        s7.shapes.add_picture(str(DOC_IMG_DIR / fname), Inches(lx), Inches(ty), width=Inches(6.10))
    add_caption(
        s7, 0.55, 6.22, 12.25, 0.55,
        "Clean original left unchanged (passthrough, inf dB, SSIM=1.0000) | Bright (+90): +4.79 dB, +0.1086 SSIM | LowContrast (45%): mean shifted 81->147, stretching around 128 gives -0.55 dB.",
        size_pt=9.6, color=SLATE, align=PP_ALIGN.CENTER,
    )

    # ---- Slide 8: Verification, Demo & Conclusion ----
    s8 = new_slide(prs, 8, "Verification, Live Demo & Conclusion")
    add_bullets(s8, 0.65, 1.28, 6.10, 4.95, [
        ("Automated make test:", "9/9 image suites + 7 sub-3x3 shapes + row-band splits + fusion + analyzer + adaptive + PSNR/SSIM + error/tiny-band guards."),
        ("Isolated ThreadSanitizer:", "Built in build_tsan/test_runner_tsan (-fsanitize=thread -O1); verified 0 data races across all parallel kernels and pipelines."),
        ("Error Handling:", "Rejects bad --threads (0, 999, abc), bad --pipeline syntax, malformed PGMs, OOM, and clamps images with h < threads cleanly."),
        ("Interactive Menu (0-15):", "Single filters, batch apply-all, custom pipelines, auto-enhance, quality table, benchmark mode, thread count (14) & SIMD variant (15)."),
        ("Phase 20 Demo Script:", "./scripts/demo.sh runs --auto on dark & noisy images, prints decisions, checks photo-enhance fusion, and opens phase18_scalability.png."),
    ], size_pt=12.0, space_after=8)

    s8.shapes.add_picture(str(BENCH_DIR / "phase18_throughput.png"), Inches(6.95), Inches(1.42), width=Inches(5.95))
    add_card(
        s8, 6.95, 4.10, 5.95, 2.05,
        "Key Takeaway",
        "Combining x86-64 assembly, AVX2/SSE2 SIMD, persistent POSIX threads, and pipeline fusion accelerates established filters by up to 144.5x (cache-resident) and 9.6x (4K DRAM-bound), cuts multi-stage memory passes by 4x, and safely automates enhancement — backed by 100% reproducible CSV data, charts, and zero-race verification.",
        fill=RGBColor(0xEC, 0xFD, 0xF5), border=TEAL, title_color=TEAL,
    )

    prs.save(str(OUTPUT_PPTX))
    print(f"Saved Final Presentation: {OUTPUT_PPTX} ({len(prs.slides)} slides)")


if __name__ == "__main__":
    build_deck()
