#!/usr/bin/env python3
"""
Generate the 6-slide ADLD&CO EL Phase-I PowerPoint presentation for the
SIMD-Accelerated x86-64 Assembly Image Filter Engine, matching the official
RV College of Engineering EL Phase-I format.

Usage:
    python scripts/generate_ppt.py
Output:
    docs/SIMD_Image_Filter_Engine_Phase1.pptx
"""

from pathlib import Path
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "docs" / "assets"
LOGO_PATH = ASSETS_DIR / "rvce_logo.png"
CAMPUS_PATH = ASSETS_DIR / "rvce_campus.jpg"
OUTPUT_PPTX = REPO_ROOT / "docs" / "SIMD_Image_Filter_Engine_Phase1.pptx"

FONT_NAME = "Bookman Old Style"
NAVY = RGBColor(0x00, 0x20, 0x60)
BORDER_BLUE = RGBColor(0x42, 0x71, 0x9B)
CRIMSON = RGBColor(0xC0, 0x00, 0x00)
LIGHT_BLUE = RGBColor(0xE6, 0xED, 0xF8)
FOOTER_PURPLE = RGBColor(0x42, 0x2C, 0x75)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def set_run_font(run, size_pt, bold=False, italic=False, color=NAVY, font_name=FONT_NAME):
    run.font.name = font_name
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:latin", "a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = etree.SubElement(rPr, qn(tag))
        el.set("typeface", font_name)


def clear_shadow(shp):
    """Disable default theme drop-shadow on auto-shapes so boxes stay crisp and flat."""
    shp.shadow.inherit = False
    spPr = shp._element.spPr
    eff = spPr.find(qn("a:effectLst"))
    if eff is None:
        etree.SubElement(spPr, qn("a:effectLst"))
    style = shp._element.find(qn("p:style"))
    if style is not None:
        eref = style.find(qn("a:effectRef"))
        if eref is not None:
            eref.set("idx", "0")


def round_picture_corners(pic, adj_val=8000):
    """Apply rounded-rectangle geometry to a picture shape matching the RVCE title slide."""
    spPr = pic._element.spPr
    geom = spPr.find(qn("a:prstGeom"))
    if geom is not None:
        spPr.remove(geom)
    geom = etree.SubElement(spPr, qn("a:prstGeom"))
    geom.set("prst", "roundRect")
    avLst = etree.SubElement(geom, qn("a:avLst"))
    gd = etree.SubElement(avLst, qn("a:gd"))
    gd.set("name", "adj")
    gd.set("fmla", f"val {adj_val}")


def configure_bullet(paragraph, enabled=True, mar_l=380000, indent=-210000, spc_aft_pts=720):
    pPr = paragraph._p.get_or_add_pPr()
    pPr.set("marL", str(mar_l if enabled else 0))
    pPr.set("indent", str(indent if enabled else 0))
    pPr.set("algn", "l")
    for child_tag in ("a:spcAft", "a:buNone", "a:buChar"):
        existing = pPr.find(qn(child_tag))
        if existing is not None:
            pPr.remove(existing)
    if spc_aft_pts is not None:
        spc_aft = etree.SubElement(pPr, qn("a:spcAft"))
        spc_pts = etree.SubElement(spc_aft, qn("a:spcPts"))
        spc_pts.set("val", str(spc_aft_pts))
    if enabled:
        bu = etree.SubElement(pPr, qn("a:buChar"))
        bu.set("char", "\u2022")
    else:
        etree.SubElement(pPr, qn("a:buNone"))


def add_chrome(slide, slide_num):
    """Add RVCE header logo (top-left) and standard RVCE footer on every slide."""
    slide.shapes.add_picture(
        str(LOGO_PATH),
        Inches(0.00),
        Inches(0.00),
        Inches(2.41),
        Inches(1.09),
    )

    motto_box = slide.shapes.add_textbox(Inches(5.53), Inches(7.00), Inches(2.28), Inches(0.24))
    tf = motto_box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = "Go, change the world"
    set_run_font(run, 11.5, bold=True, italic=True, color=FOOTER_PURPLE)

    num_box = slide.shapes.add_textbox(Inches(10.14), Inches(6.94), Inches(3.00), Inches(0.40))
    ntf = num_box.text_frame
    ntf.vertical_anchor = MSO_ANCHOR.MIDDLE
    ntf.margin_left = Emu(91425)
    ntf.margin_right = Emu(91425)
    ntf.margin_top = Emu(45700)
    ntf.margin_bottom = Emu(45700)
    np = ntf.paragraphs[0]
    np.alignment = PP_ALIGN.RIGHT
    nrun = np.add_run()
    nrun.text = str(slide_num)
    set_run_font(nrun, 12.0, bold=True, italic=False, color=NAVY)


def add_title(slide, lines, left, top, width, height, size_pt):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Emu(91425)
    tf.margin_right = Emu(91425)
    tf.margin_top = Emu(45700)
    tf.margin_bottom = Emu(45700)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        r = p.add_run()
        r.text = line
        set_run_font(r, size_pt, bold=True, color=CRIMSON)
    return box


def add_rounded_banner(slide, left, top, width, height, lines, size_pt):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    shp.adjustments[0] = 0.16667
    shp.fill.solid()
    shp.fill.fore_color.rgb = NAVY
    shp.line.color.rgb = BORDER_BLUE
    shp.line.width = Emu(12700)
    clear_shadow(shp)

    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Emu(91425)
    tf.margin_right = Emu(91425)
    tf.margin_top = Emu(45700)
    tf.margin_bottom = Emu(45700)
    for idx, line in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        p.space_before = Pt(0)
        p.space_after = Pt(0)
        p.line_spacing = 1.0
        r = p.add_run()
        r.text = line
        set_run_font(r, size_pt, bold=True, color=WHITE)
    return shp


def add_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333333333333334)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    prs.core_properties.title = "SIMD-Accelerated x86-64 Assembly Engine for Real-Time Image Filtering and Enhancement"
    prs.core_properties.author = "P S Yashas, Nishan Jain B, Prakhyath L"
    prs.core_properties.subject = "ADLD&CO - Experiential Learning Phase-I"

    # ------------------------------------------------------------------
    # Slide 1: Title Slide
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank_layout)
    campus_pic = s1.shapes.add_picture(
        str(CAMPUS_PATH),
        Inches(0.46),
        Inches(1.17),
        Inches(12.49),
        Inches(4.26),
    )
    round_picture_corners(campus_pic, adj_val=8000)
    add_rounded_banner(
        s1,
        0.38,
        4.54,
        12.57,
        1.10,
        [
            "SIMD-ACCELERATED x86-64 ASSEMBLY ENGINE",
            "for Real-Time Image Filtering and Enhancement",
        ],
        size_pt=24.0,
    )
    add_rounded_banner(
        s1,
        0.38,
        5.78,
        12.49,
        1.10,
        ["ADLD&CO \u2013 Experiential Learning Phase-I"],
        size_pt=29.0,
    )
    add_chrome(s1, 1)
    add_notes(
        s1,
        "RV College of Engineering - Dept. of CSE | ADLD&CO Experiential Learning Phase-I.\n"
        "Team: P S Yashas (1RV25CS118), Nishan Jain B (1RV25CS114), Prakhyath L (1RV25CS126).",
    )

    # ------------------------------------------------------------------
    # Slide 2: Presentation Outline
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank_layout)
    add_chrome(s2, 2)
    add_title(s2, ["EL Phase-I", "Presentation Outline"], 2.39, 0.10, 8.91, 1.44, 40.0)
    b2 = s2.shapes.add_textbox(Inches(1.04), Inches(2.08), Inches(11.46), Inches(3.75))
    tf2 = b2.text_frame
    tf2.word_wrap = True
    tf2.vertical_anchor = MSO_ANCHOR.TOP
    tf2.margin_left = tf2.margin_right = tf2.margin_top = tf2.margin_bottom = Emu(76200)
    for idx, item in enumerate(["Problem Definition", "Objectives", "Methodology"]):
        p = tf2.paragraphs[0] if idx == 0 else tf2.add_paragraph()
        configure_bullet(p, enabled=True, mar_l=285750, indent=-171450, spc_aft_pts=850)
        r = p.add_run()
        r.text = item
        set_run_font(r, 28.0, bold=False, color=NAVY)
    add_notes(s2, "Outline covering Problem Definition, Objectives, and Methodology.")

    # ------------------------------------------------------------------
    # Slide 3: Problem Definition
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank_layout)
    add_chrome(s3, 3)
    add_title(s3, ["Problem Definition"], 1.64, 0.00, 11.19, 1.18, 36.0)
    b3 = s3.shapes.add_textbox(Inches(0.73), Inches(1.32), Inches(11.98), Inches(5.42))
    tf3 = b3.text_frame
    tf3.word_wrap = True
    tf3.vertical_anchor = MSO_ANCHOR.TOP
    tf3.margin_left = tf3.margin_right = tf3.margin_top = tf3.margin_bottom = Emu(76200)
    s3_items = [
        ("PROBLEM DEFINITION:", True, False, 520),
        (
            "Raw grayscale images may exhibit random noise, low contrast, blur and indistinct structural edges.",
            False,
            True,
            720,
        ),
        (
            "Scalar pixel-by-pixel loops execute slowly on high-resolution images within sequential CPU pipelines.",
            False,
            True,
            720,
        ),
        ("CONTEXT:", True, False, 520),
        (
            "Point-wise and 3\u00d73 spatial convolution filters require fast effective addressing under tight compute budgets.",
            False,
            True,
            720,
        ),
        ("SIGNIFICANCE:", True, False, 520),
        (
            "x86-64 SIMD vectorization (SSE2/AVX2) exploits data-level parallelism while delivering byte-exact output and low latency.",
            False,
            True,
            720,
        ),
    ]
    for idx, (txt, is_bold, is_bullet, spc) in enumerate(s3_items):
        p = tf3.paragraphs[0] if idx == 0 else tf3.add_paragraph()
        configure_bullet(p, enabled=is_bullet, mar_l=380000, indent=-210000, spc_aft_pts=spc)
        r = p.add_run()
        r.text = txt
        set_run_font(r, 22.0, bold=is_bold, color=NAVY)
    add_notes(
        s3,
        "Motivates data-level parallelism on x86-64 for real-time P5 grayscale PGM filtering across five filters.",
    )

    # ------------------------------------------------------------------
    # Slide 4: Objectives
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank_layout)
    add_chrome(s4, 4)
    add_title(s4, ["Objectives"], 2.40, 0.00, 8.91, 1.13, 40.0)
    b4 = s4.shapes.add_textbox(Inches(0.83), Inches(1.25), Inches(11.67), Inches(5.52))
    tf4 = b4.text_frame
    tf4.word_wrap = True
    tf4.vertical_anchor = MSO_ANCHOR.TOP
    tf4.margin_left = tf4.margin_right = tf4.margin_top = tf4.margin_bottom = Emu(76200)
    s4_items = [
        ("Main Objective:", True, False, 520),
        (
            "Develop a real-time image filtering engine in x86-64 NASM Assembly using SSE2/AVX2 SIMD instructions for fast grayscale PGM enhancement.",
            False,
            False,
            720,
        ),
        ("Specific Objectives:", True, False, 520),
        (
            "Build a C11 driver with strict P5 PGM header parsing, 16-byte aligned buffers and clock_gettime timing.",
            False,
            True,
            720,
        ),
        (
            "Implement five C reference filters and scalar x86-64 baselines obeying System V ABI register discipline.",
            False,
            True,
            720,
        ),
        (
            "Accelerate pixel and 3\u00d73 convolution kernels using SSE2/AVX2 widening, psrldq reuse and loop unrolling.",
            False,
            True,
            720,
        ),
        (
            "Verify byte-exactness (MaxDiff = 0) on odd image sizes and benchmark multi-size speedups to CSV and plots.",
            False,
            True,
            720,
        ),
    ]
    for idx, (txt, is_bold, is_bullet, spc) in enumerate(s4_items):
        p = tf4.paragraphs[0] if idx == 0 else tf4.add_paragraph()
        configure_bullet(p, enabled=is_bullet, mar_l=380000, indent=-210000, spc_aft_pts=spc)
        r = p.add_run()
        r.text = txt
        set_run_font(r, 22.0, bold=is_bold, color=NAVY)
    add_notes(
        s4,
        "Covers C11 P5 driver, five filters (Invert, Sobel, Gaussian, Sharpen, Brightness/Contrast), SIMD optimizations, and verification.",
    )

    # ------------------------------------------------------------------
    # Slide 5: Methodology (Flowchart)
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank_layout)
    add_chrome(s5, 5)
    add_title(s5, ["Methodology"], 2.50, 0.00, 8.91, 0.92, 40.0)
    boxes = [
        (
            1.12,
            LIGHT_BLUE,
            NAVY,
            "PGM (P5) Input & Validation",
            "Parse # comments, verify maxval = 255 and load pixels",
        ),
        (
            2.26,
            LIGHT_BLUE,
            NAVY,
            "16B-Aligned Memory & ABI Dispatch",
            "Allocate aligned src/dst buffers; pass args in rdi, rsi, edx, ecx",
        ),
        (
            3.40,
            NAVY,
            WHITE,
            "x86-64 Address & Vector Engine",
            "Compute Base + y\u00d7w + x; process 16\u201332 px per SIMD iteration",
        ),
        (
            4.53,
            NAVY,
            WHITE,
            "Pixel & 3\u00d73 Convolution Execution",
            "Invert, Brightness/Contrast, Gaussian, Sharpen and Sobel (clamp & tails)",
        ),
        (
            5.67,
            LIGHT_BLUE,
            NAVY,
            "PGM Output & Evaluation",
            "Verify byte-exact output (MaxDiff = 0) and measure median speedup",
        ),
    ]
    for idx, (top_in, fill_rgb, txt_rgb, heading, sub) in enumerate(boxes):
        bx = s5.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE,
            Inches(2.34),
            Inches(top_in),
            Inches(8.65),
            Inches(0.81),
        )
        bx.adjustments[0] = 0.10256
        bx.fill.solid()
        bx.fill.fore_color.rgb = fill_rgb
        bx.line.color.rgb = NAVY
        bx.line.width = Emu(14288)
        clear_shadow(bx)
        tf = bx.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(28575)

        p0 = tf.paragraphs[0]
        p0.alignment = PP_ALIGN.CENTER
        r0 = p0.add_run()
        r0.text = heading
        set_run_font(r0, 19.0, bold=True, color=txt_rgb)

        p1 = tf.add_paragraph()
        p1.alignment = PP_ALIGN.CENTER
        r1 = p1.add_run()
        r1.text = sub
        set_run_font(r1, 15.0, bold=False, color=txt_rgb)

        if idx < 4:
            arrow_tops = [1.98, 3.11, 4.25, 5.39]
            arr = s5.shapes.add_shape(
                MSO_SHAPE.DOWN_ARROW,
                Inches(6.54),
                Inches(arrow_tops[idx]),
                Inches(0.25),
                Inches(0.25),
            )
            arr.adjustments[0] = 0.5
            arr.adjustments[1] = 0.5
            arr.fill.solid()
            arr.fill.fore_color.rgb = NAVY
            arr.line.fill.background()
            clear_shadow(arr)
    add_notes(s5, "End-to-end pipeline flowchart matching the ADLD&CO project architecture.")

    # ------------------------------------------------------------------
    # Slide 6: Methodology (4 Detailed Phases)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank_layout)
    add_chrome(s6, 6)
    add_title(s6, ["Methodology"], 2.50, 0.00, 8.91, 0.92, 40.0)
    b6 = s6.shapes.add_textbox(Inches(0.75), Inches(1.18), Inches(11.98), Inches(5.52))
    tf6 = b6.text_frame
    tf6.word_wrap = True
    tf6.vertical_anchor = MSO_ANCHOR.TOP
    tf6.margin_left = tf6.margin_right = tf6.margin_top = tf6.margin_bottom = Emu(76200)
    s6_items = [
        ("1. PGM Input Parsing & Buffer Setup", True, False, 520),
        (
            "Validate binary P5 headers, skip # comments, and allocate separate 16-byte aligned src and dst buffers.",
            False,
            True,
            720,
        ),
        ("2. Ground-Truth C & Scalar ASM Baselines", True, False, 520),
        (
            "Fix border/clamping rules in C references and implement scalar NASM baselines respecting System V callee-saved registers.",
            False,
            True,
            720,
        ),
        ("3. SIMD Vectorization & Optimization", True, False, 520),
        (
            "Process 16\u201364 px per loop via SSE2/AVX2 widening, psrldq row reuse, loop unrolling and scalar tails.",
            False,
            True,
            720,
        ),
        ("4. Verification & Empirical Benchmarking", True, False, 520),
        (
            "Confirm MaxDiff = 0 across standard/odd PGMs and export multi-size median speedups to CSV and charts.",
            False,
            True,
            720,
        ),
    ]
    for idx, (txt, is_bold, is_bullet, spc) in enumerate(s6_items):
        p = tf6.paragraphs[0] if idx == 0 else tf6.add_paragraph()
        configure_bullet(p, enabled=is_bullet, mar_l=380000, indent=-210000, spc_aft_pts=spc)
        r = p.add_run()
        r.text = txt
        set_run_font(r, 21.0, bold=is_bold, color=NAVY)
    add_notes(
        s6,
        "Verified 9/9 core suites + 7 sub-3x3 edge shapes (MaxDiff=0); SSE2 achieves 3.7x-91.9x speedup over Scalar ASM.",
    )

    OUTPUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PPTX))
    print(f"Generated: {OUTPUT_PPTX} ({OUTPUT_PPTX.stat().st_size} bytes)")


if __name__ == "__main__":
    build_presentation()
