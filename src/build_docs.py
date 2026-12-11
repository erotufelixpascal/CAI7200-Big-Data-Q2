"""
build_docs.py
-------------
Builds the Word documents from the Markdown sources in report/:

  report/CAI7200_Q2_Report.docx   <- title page + TOC + report/sections/*.md (in order)
  report/Study_Summary.docx       <- report/Study_Summary.md

Supports the Markdown used in this project: #/##/### headings, paragraphs,
bullets (2 levels), numbered lists, tables, images, block quotes (captions),
fenced code blocks, and inline **bold**, *italic* and `code`.

Run:  .venv\\Scripts\\python.exe src\\build_docs.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
OUT_DIR = Path(os.environ.get("BUILD_OUT", REPORT))   # override to build a scratch copy
SECTIONS = REPORT / "sections"

# Report order: tasks first, then appendices. Missing files are skipped.
SECTION_ORDER = [
    "executive_summary.md",
    "task1_sources_characteristics.md",
    "task2_architecture.md",
    "task3_storage.md",
    "task4_distributed_processing.md",
    "task5_spark_implementation.md",
    "task6_realtime_analytics.md",
    "task7_predictive_analytics.md",
    "task8_technology_justification.md",
    "references.md",
    "appendix_a_technology_reference.md",
    "appendix_b_code_listings.md",
]

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
PORTRAIT_W, LANDSCAPE_W = Inches(6.2), Inches(9.4)   # A4 text width with 1-inch margins
INLINE = re.compile(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*\s][^*]*\*)")


# ---------------------------------------------------------------- helpers
def shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def add_inline(par, text: str, size: float | None = None, bold_all=False) -> None:
    """Add text with **bold**, *italic* and `code` runs to a paragraph."""
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            add_inline(par, tok[2:-2], size=size, bold_all=True)   # allows `code` inside bold
            continue
        elif tok.startswith("`") and tok.endswith("`"):
            run = par.add_run(tok[1:-1]); run.font.name = "Consolas"
            run.font.color.rgb = RGBColor(0x8B, 0x1A, 0x1A)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            run = par.add_run(tok[1:-1]); run.italic = True
        else:
            run = par.add_run(tok)
        if bold_all:
            run.bold = True
        if size:
            run.font.size = Pt(size)


def add_toc(doc) -> None:
    par = doc.add_paragraph()
    run = par.add_run()
    for tag, txt in (("begin", None), (None, 'TOC \\o "1-2" \\h \\z \\u'), ("separate", None),
                     (None, None), ("end", None)):
        if tag:
            fld = OxmlElement("w:fldChar"); fld.set(qn("w:fldCharType"), tag)
            run._r.append(fld)
        elif txt:
            instr = OxmlElement("w:instrText"); instr.set(qn("xml:space"), "preserve")
            instr.text = txt; run._r.append(instr)
        else:
            t = OxmlElement("w:t")
            t.text = "Right-click here and choose 'Update Field' to build the table of contents."
            run._r.append(t)


def setup_styles(doc) -> None:
    st = doc.styles["Normal"]
    st.font.name = "Calibri"; st.font.size = Pt(11)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    st.paragraph_format.space_after = Pt(6)
    for name, size in (("Heading 1", 18), ("Heading 2", 14), ("Heading 3", 12)):
        h = doc.styles[name]
        h.font.name = "Calibri"; h.font.size = Pt(size); h.font.color.rgb = ACCENT
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)          # A4
    sec.orientation = WD_ORIENT.PORTRAIT
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(1))


def add_page_numbers(doc) -> None:
    par = doc.sections[0].footer.paragraphs[0]
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = par.add_run()
    for tag, txt in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            f = OxmlElement("w:fldChar"); f.set(qn("w:fldCharType"), tag); run._r.append(f)
        else:
            i = OxmlElement("w:instrText"); i.text = txt; run._r.append(i)




def set_orientation(sec, landscape: bool) -> None:
    w, h = sec.page_width, sec.page_height
    if (landscape and w < h) or (not landscape and w > h):
        sec.page_width, sec.page_height = h, w
    sec.orientation = WD_ORIENT.LANDSCAPE if landscape else WD_ORIENT.PORTRAIT


def add_figure(doc, md_path: Path, alt: str, src: str, caption: str | None = None) -> None:
    """picture (+ caption below). Alt text starting with 'landscape' puts it on its own landscape page."""
    img = (md_path.parent / src).resolve()
    landscape = alt.lower().startswith("landscape")
    if landscape:
        set_orientation(doc.add_section(WD_SECTION.NEW_PAGE), True)
    if img.exists():
        doc.add_picture(str(img), width=LANDSCAPE_W if landscape else PORTRAIT_W)
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
    if caption:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_inline(p, caption, size=10)
        for r in p.runs:
            r.italic = True
    if landscape:
        set_orientation(doc.add_section(WD_SECTION.NEW_PAGE), False)


# ---------------------------------------------------------------- markdown
def render_table(doc, rows: list[str]) -> None:
    # split on unescaped pipes only; "\|" inside a cell is a literal pipe
    cells = [[c.strip().replace("\\|", "|") for c in re.split(r"(?<!\\)\|", r.strip()[1:-1])]
             for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    ncol = len(header)
    table = doc.add_table(rows=1 + len(body), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # column widths in proportion to the text each column holds (dampened), instead of Word's
    # autofit, which lets long unbreakable paths squeeze the descriptive columns
    def visible(t):
        return len(re.sub(r"[*`]", "", t))
    weights = []
    for c_i in range(ncol):
        lens = [visible(r[c_i]) for r in [header] + body if c_i < len(r)]
        weights.append(max(5.0, min(60.0, sum(lens) / max(len(lens), 1))) ** 0.75)
    table.autofit = False
    widths = [PORTRAIT_W * w / sum(weights) for w in weights]
    for c_i, col in enumerate(table.columns):      # Word reads the grid columns, not only the cells
        col.width = int(widths[c_i])
    tbl_pr = table._tbl.tblPr                        # fixed layout so Word keeps these widths
    layout = OxmlElement("w:tblLayout"); layout.set(qn("w:type"), "fixed"); tbl_pr.append(layout)
    for r_i, row in enumerate([header] + body):
        for c_i in range(ncol):
            txt = row[c_i] if c_i < len(row) else ""
            cell = table.rows[r_i].cells[c_i]
            cell.width = int(widths[c_i])
            cell.paragraphs[0].paragraph_format.space_after = Pt(0)
            add_inline(cell.paragraphs[0], txt, size=9, bold_all=(r_i == 0))
            if r_i == 0:
                shade(cell, "D9E2F3")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def render_markdown(doc, md_path: Path, first_h1_break: bool) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i, seen_h1 = 0, False
    while i < len(lines):
        raw = lines[i]
        line = raw.strip()

        if not line or line == "---":
            i += 1; continue

        # fenced code block
        if line.startswith("```"):
            code = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            i += 1
            indent = min((len(c) - len(c.lstrip()) for c in code if c.strip()), default=0)
            table = doc.add_table(rows=1, cols=1); table.style = "Table Grid"
            if len(code) <= 45:   # keep short code blocks on one page
                tr_pr = table.rows[0]._tr.get_or_add_trPr()
                cant = OxmlElement("w:cantSplit"); tr_pr.append(cant)
            cell = table.rows[0].cells[0]; shade(cell, "F3F3F3")
            p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(0)
            run = p.add_run("\n".join(c[indent:] for c in code))
            run.font.name = "Consolas"; run.font.size = Pt(8.5)
            doc.add_paragraph().paragraph_format.space_after = Pt(2)
            continue

        # headings
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m:
            level = len(m.group(1))
            if level == 1 and (seen_h1 or first_h1_break):
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            seen_h1 = seen_h1 or level == 1
            doc.add_heading(m.group(2).replace("**", "").replace("`", ""), level=level)
            i += 1; continue

        # table
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            render_table(doc, rows); continue

        # image
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", line)
        if m:
            add_figure(doc, md_path, m.group(1), m.group(2))
            i += 1; continue

        # caption written before its image in the Markdown -> image first, caption below
        if line.startswith("> **Figure"):
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            m = re.match(r"^!\[(.*?)\]\((.*?)\)", lines[j].strip()) if j < len(lines) else None
            if m:
                add_figure(doc, md_path, m.group(1), m.group(2), caption=line.lstrip("> ").strip())
                i = j + 1; continue

        # block quote -> caption / note
        if line.startswith(">"):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_inline(p, line.lstrip("> ").strip(), size=10)
            for r in p.runs:
                r.italic = True
            i += 1; continue

        # bullets (2 levels)
        m = re.match(r"^(\s*)[-*]\s+(.*)", raw)
        if m:
            style = "List Bullet 2" if len(m.group(1)) >= 2 else "List Bullet"
            p = doc.add_paragraph(style=style)
            add_inline(p, m.group(2)); p.paragraph_format.space_after = Pt(2)
            i += 1; continue

        # numbered list (manual numbers so each list restarts at 1)
        m = re.match(r"^(\d+)\.\s+(.*)", line)
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.35)
            p.paragraph_format.first_line_indent = Inches(-0.25)
            p.paragraph_format.space_after = Pt(3)
            p.add_run(f"{m.group(1)}.\t")
            add_inline(p, m.group(2))
            i += 1; continue

        # plain paragraph (join soft-wrapped lines)
        buf = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(
                r"^\s*(#|\||>|!\[|```|[-*]\s|\d+\.\s)", lines[i]):
            buf.append(lines[i].strip()); i += 1
        add_inline(doc.add_paragraph(), " ".join(buf))


# ---------------------------------------------------------------- builders
def build_report() -> Path:
    doc = Document(); setup_styles(doc); add_page_numbers(doc)

    for _ in range(4):
        doc.add_paragraph()
    for text, size, bold in [
        ("UNIVERSAL TECHNOLOGY AND MANAGEMENT UNIVERSITY (UTAMU)", 14, True),
        ("School of Computing and Engineering", 12, False),
        ("Master of Artificial Intelligence & Data Science", 12, False),
        ("", 12, False),
        ("CAI 7200: Big Data Analytics", 13, True),
        ("Final Examination Project", 12, False),
        ("", 12, False),
        ("Question 2", 16, True),
        ("Design of a Big Data Analytics System for Environmental Monitoring "
         "and Disaster Prediction", 18, True),
        ("", 12, False), ("", 12, False),
        ("Student Name: Erotu Felix Pascal", 12, False),
        ("Registration Number: MAY26/MAIDS/0056U", 12, False),
        ("Submission Date: 11 December 2026", 12, False),
    ]:
        p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.font.size = Pt(size); r.bold = bold
        if size >= 16:
            r.font.color.rgb = ACCENT
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    doc.add_heading("Table of Contents", level=1)
    add_toc(doc)

    for name in SECTION_ORDER:
        path = SECTIONS / name
        if path.exists():
            render_markdown(doc, path, first_h1_break=True)

    out = OUT_DIR / "CAI7200_Q2_Report.docx"
    doc.save(out)
    return out


def build_summary() -> Path:
    doc = Document(); setup_styles(doc); add_page_numbers(doc)
    render_markdown(doc, REPORT / "Study_Summary.md", first_h1_break=False)
    out = OUT_DIR / "Study_Summary.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    for path in (build_report(), build_summary()):
        print("Built", path)
