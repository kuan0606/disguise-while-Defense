"""Generate a publication-grade, Japanese Minimalist Editorial Word (.docx)
technical report directly from report/Technical_Report.html.

Output:
  report/Technical_Report.docx  (A4, 12pt body, single-spaced, 6 embedded figures)
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Mm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT_HTML = ROOT / "report" / "Technical_Report.html"
REPORT_DOCX = ROOT / "report" / "Technical_Report.docx"

# Japanese Minimalist Editorial Palette
HEX_BG = "F8F6F2"
HEX_HEADER = "F4F1EA"
HEX_CODE_BG = "F2EFE9"
HEX_BORDER = "E5E0D8"
HEX_BORDER_DARK = "8E8980"
HEX_MATCHA = "4E6B56"
HEX_MATCHA_TINT = "EEF3EF"
HEX_TERRACOTTA = "B36347"
HEX_TERRACOTTA_TINT = "F8EFEA"

RGB_INK = RGBColor(0x22, 0x22, 0x22)
RGB_MUTED = RGBColor(0x66, 0x62, 0x5C)
RGB_MATCHA = RGBColor(0x4E, 0x6B, 0x56)
RGB_MATCHA_DARK = RGBColor(0x2E, 0x47, 0x35)
RGB_TERRACOTTA = RGBColor(0x8C, 0x43, 0x2B)

FONT_BODY_EA = "Microsoft JhengHei"
FONT_BODY_LATIN = "Calibri"
FONT_SERIF_EA = "PMingLiU"
FONT_SERIF_LATIN = "Georgia"
FONT_MONO = "Consolas"
FONT_MATH = "Cambria Math"


def _set_run_fonts(run: Any, latin: str, east_asia: str) -> None:
    run.font.name = latin
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), latin)
    rFonts.set(qn("w:hAnsi"), latin)
    rFonts.set(qn("w:eastAsia"), east_asia)
    rFonts.set(qn("w:cs"), latin)


def _set_run_shading(run: Any, fill_hex: str) -> None:
    rPr = run._r.get_or_add_rPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    rPr.append(shd)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_margins(cell: Any, top: int = 45, bottom: int = 45, left: int = 90, right: int = 90) -> None:
    """Set table cell margins in dxa (1 pt = 20 dxa)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_borders(cell: Any, **borders: tuple[str, int, str]) -> None:
    """borders: side -> (val, sz_eighths_pt, color_hex)."""
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = tcPr.find(qn("w:tcBorders"))
    if tcBorders is None:
        tcBorders = OxmlElement("w:tcBorders")
        tcPr.append(tcBorders)
    for side, (val, sz, color) in borders.items():
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tcBorders.append(el)


def _set_table_borders(table: Any, **borders: tuple[str, int, str]) -> None:
    tblPr = table._tbl.tblPr
    tblBorders = tblPr.find(qn("w:tblBorders"))
    if tblBorders is not None:
        tblPr.remove(tblBorders)
    tblBorders = OxmlElement("w:tblBorders")
    for side, (val, sz, color) in borders.items():
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        if val != "none":
            el.set(qn("w:sz"), str(sz))
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        tblBorders.append(el)
    tblPr.append(tblBorders)


def _set_table_width_mm(table: Any, width_mm: float) -> None:
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    dxa = int(round(width_mm * 56.6929))
    tblW.set(qn("w:w"), str(dxa))
    tblW.set(qn("w:type"), "dxa")


def _set_row_cant_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _set_paragraph_borders(p: Any, **borders: tuple[str, int, str]) -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    for side, (val, sz, color) in borders.items():
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), "4")
        el.set(qn("w:color"), color)
        pBdr.append(el)
    pPr.append(pBdr)


def _add_page_number_fields(paragraph: Any) -> None:
    def _field(instr: str) -> None:
        r1 = paragraph.add_run()
        r1.font.size = Pt(8.5)
        r1.font.color.rgb = RGB_MUTED
        _set_run_fonts(r1, FONT_BODY_LATIN, FONT_BODY_EA)
        fld1 = OxmlElement("w:fldChar")
        fld1.set(qn("w:fldCharType"), "begin")
        r1._r.append(fld1)

        r2 = paragraph.add_run()
        r2.font.size = Pt(8.5)
        r2.font.color.rgb = RGB_MUTED
        _set_run_fonts(r2, FONT_BODY_LATIN, FONT_BODY_EA)
        it = OxmlElement("w:instrText")
        it.set(qn("xml:space"), "preserve")
        it.text = f" {instr} "
        r2._r.append(it)

        r3 = paragraph.add_run()
        r3.font.size = Pt(8.5)
        r3.font.color.rgb = RGB_MUTED
        _set_run_fonts(r3, FONT_BODY_LATIN, FONT_BODY_EA)
        fld2 = OxmlElement("w:fldChar")
        fld2.set(qn("w:fldCharType"), "separate")
        r3._r.append(fld2)

        r4 = paragraph.add_run()
        r4.font.size = Pt(8.5)
        r4.font.color.rgb = RGB_MUTED
        _set_run_fonts(r4, FONT_BODY_LATIN, FONT_BODY_EA)
        fld3 = OxmlElement("w:fldChar")
        fld3.set(qn("w:fldCharType"), "end")
        r4._r.append(fld3)

    for text, field in (("第 ", "PAGE"), (" / ", "NUMPAGES"), (" 頁", None)):
        r = paragraph.add_run(text)
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGB_MUTED
        _set_run_fonts(r, FONT_BODY_LATIN, FONT_BODY_EA)
        if field:
            _field(field)


def _clean_text(s: str) -> str:
    return re.sub(r"[ \t\r\n]+", " ", s)


def _render_inline(
    paragraph: Any,
    node: Any,
    size_pt: float = 12.0,
    color: RGBColor = RGB_INK,
    latin_font: str = FONT_BODY_LATIN,
    ea_font: str = FONT_BODY_EA,
    bold: bool = False,
    italic: bool = False,
    sub: bool = False,
    sup: bool = False,
    is_code: bool = False,
) -> None:
    if isinstance(node, NavigableString):
        txt = _clean_text(str(node))
        if not txt:
            return
        run = paragraph.add_run(txt)
        run.bold = bold
        run.italic = italic
        run.font.subscript = sub
        run.font.superscript = sup
        run.font.color.rgb = color
        if is_code:
            run.font.size = Pt(max(8.0, size_pt - 2.0))
            _set_run_fonts(run, FONT_MONO, FONT_BODY_EA)
            _set_run_shading(run, HEX_CODE_BG)
        else:
            run.font.size = Pt(size_pt)
            _set_run_fonts(run, latin_font, ea_font)
        return

    if not isinstance(node, Tag):
        return

    name = node.name.lower()
    if name == "br":
        paragraph.add_run().add_break()
        return

    n_bold = bold or name in {"strong", "b"}
    n_italic = italic or name in {"em", "i"}
    n_sub = sub or name == "sub"
    n_sup = sup or name == "sup"
    n_code = is_code or name == "code"

    for child in node.children:
        _render_inline(
            paragraph,
            child,
            size_pt=size_pt,
            color=color,
            latin_font=latin_font,
            ea_font=ea_font,
            bold=n_bold,
            italic=n_italic,
            sub=n_sub,
            sup=n_sup,
            is_code=n_code,
        )


def _disable_snap_to_grid(p: Any) -> None:
    pPr = p._p.get_or_add_pPr()
    el = pPr.find(qn("w:snapToGrid"))
    if el is None:
        el = OxmlElement("w:snapToGrid")
        pPr.append(el)
    el.set(qn("w:val"), "0")


def _style_body_p(
    p: Any,
    space_after: float = 2.0,
    space_before: float = 0.0,
    line_spacing_pt: float | None = 14.5,
) -> None:
    _disable_snap_to_grid(p)
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    if line_spacing_pt is not None:
        pf.line_spacing = Pt(line_spacing_pt)
    else:
        pf.line_spacing = 1.0
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def _add_callout_box(
    doc: Document,
    tag: Tag,
    fill_hex: str,
    accent_hex: str,
    size_pt: float = 10.5,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_width_mm(tbl, 184.0)
    _set_row_cant_split(tbl.rows[0])
    cell = tbl.cell(0, 0)
    cell.width = Mm(184.0)
    _set_cell_shading(cell, fill_hex)
    _set_cell_margins(cell, top=65, bottom=65, left=130, right=110)
    _set_cell_borders(
        cell,
        top=("single", 4, HEX_BORDER),
        bottom=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
        left=("single", 20, accent_hex),
    )

    p_nodes = [c for c in tag.children if isinstance(c, Tag) and c.name == "p"]
    ls_pt = size_pt + 2.2
    if p_nodes:
        for i, p_node in enumerate(p_nodes):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            _style_body_p(p, space_after=2.0 if i < len(p_nodes) - 1 else 0.0, line_spacing_pt=ls_pt)
            _render_inline(p, p_node, size_pt=size_pt)
    else:
        # Split on top-level <br> so Word justify never stretches a line before a soft return
        groups: list[list[Any]] = [[]]
        for c in tag.children:
            if isinstance(c, Tag) and c.name.lower() == "br":
                groups.append([])
            else:
                groups[-1].append(c)
        groups = [g for g in groups if any((isinstance(x, Tag) or str(x).strip()) for x in g)]
        for i, grp in enumerate(groups):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            _style_body_p(p, space_after=1.8 if i < len(groups) - 1 else 0.0, line_spacing_pt=ls_pt)
            if i == 0 and len(groups) > 1:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for node in grp:
                _render_inline(p, node, size_pt=size_pt)

    spacer = doc.add_paragraph()
    _disable_snap_to_grid(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(1.5)
    spacer.paragraph_format.line_spacing = Pt(1.5)


def _add_equation_box(doc: Document, tag: Tag) -> None:
    spans = tag.find_all("span", recursive=False)
    formula_node = spans[0] if spans else tag
    num_text = spans[1].get_text(strip=True) if len(spans) > 1 else ""

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_width_mm(tbl, 184.0)
    _set_row_cant_split(tbl.rows[0])
    _set_table_borders(
        tbl,
        top=("single", 4, HEX_BORDER),
        bottom=("single", 4, HEX_BORDER),
        left=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
        insideH=("none", 0, "FFFFFF"),
        insideV=("none", 0, "FFFFFF"),
    )

    c0, c1 = tbl.cell(0, 0), tbl.cell(0, 1)
    c0.width = Mm(168.0)
    c1.width = Mm(16.0)
    for c in (c0, c1):
        _set_cell_shading(c, HEX_BG)
        _set_cell_margins(c, top=45, bottom=45, left=80, right=80)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p0 = c0.paragraphs[0]
    _disable_snap_to_grid(p0)
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    p0.paragraph_format.line_spacing = Pt(13.5)
    _render_inline(p0, formula_node, size_pt=10.5, latin_font=FONT_MATH, ea_font=FONT_BODY_EA)

    p1 = c1.paragraphs[0]
    _disable_snap_to_grid(p1)
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    r = p1.add_run(num_text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = RGB_MUTED
    _set_run_fonts(r, FONT_SERIF_LATIN, FONT_BODY_EA)

    spacer = doc.add_paragraph()
    _disable_snap_to_grid(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(1.5)
    spacer.paragraph_format.line_spacing = Pt(1.5)


def _add_algo_box(doc: Document, tag: Tag) -> None:
    title_el = tag.find(class_="algo-title")
    pre_el = tag.find("pre")

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_width_mm(tbl, 184.0)
    _set_row_cant_split(tbl.rows[0])
    cell = tbl.cell(0, 0)
    cell.width = Mm(184.0)
    _set_cell_shading(cell, HEX_BG)
    _set_cell_margins(cell, top=55, bottom=55, left=105, right=95)
    _set_cell_borders(
        cell,
        top=("single", 12, HEX_MATCHA),
        bottom=("single", 8, HEX_MATCHA),
        left=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
    )

    p_title = cell.paragraphs[0]
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    _set_paragraph_borders(p_title, bottom=("single", 4, HEX_BORDER))
    if title_el is not None:
        _render_inline(
            p_title,
            title_el,
            size_pt=9.5,
            color=RGB_MATCHA,
            latin_font=FONT_SERIF_LATIN,
            ea_font=FONT_SERIF_EA,
            bold=True,
        )

    if pre_el is not None:
        p_code = cell.add_paragraph()
        _disable_snap_to_grid(p_code)
        p_code.paragraph_format.space_before = Pt(1.5)
        p_code.paragraph_format.space_after = Pt(0)
        p_code.paragraph_format.line_spacing = Pt(10.0)
        run = p_code.add_run(pre_el.get_text())
        run.font.size = Pt(8.0)
        run.font.color.rgb = RGB_INK
        _set_run_fonts(run, FONT_MONO, FONT_BODY_EA)

    spacer = doc.add_paragraph()
    _disable_snap_to_grid(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(1.5)
    spacer.paragraph_format.line_spacing = Pt(1.5)


def _add_html_table(doc: Document, table_tag: Tag, is_meta: bool = False) -> None:
    caption_el = table_tag.find("caption")
    if caption_el is not None:
        p_cap = doc.add_paragraph()
        p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_cap.paragraph_format.space_before = Pt(3)
        p_cap.paragraph_format.space_after = Pt(2.5)
        p_cap.paragraph_format.keep_with_next = True
        _render_inline(
            p_cap,
            caption_el,
            size_pt=9.5,
            color=RGB_INK,
            latin_font=FONT_SERIF_LATIN,
            ea_font=FONT_SERIF_EA,
            bold=True,
        )

    rows_html: list[tuple[Tag, bool]] = []
    thead = table_tag.find("thead")
    tbody = table_tag.find("tbody")
    if thead:
        for tr in thead.find_all("tr", recursive=False):
            rows_html.append((tr, True))
    if tbody:
        for tr in tbody.find_all("tr", recursive=False):
            rows_html.append((tr, False))
    if not rows_html:
        for tr in table_tag.find_all("tr", recursive=False):
            rows_html.append((tr, False))

    # Build 2D occupancy matrix to handle arbitrary rowspan/colspan cleanly
    grid: list[list[Any]] = []
    max_cols = 0
    for r_idx, (tr, _) in enumerate(rows_html):
        while len(grid) <= r_idx:
            grid.append([])
        col_ptr = 0
        for cell_tag in tr.find_all(["th", "td"], recursive=False):
            while col_ptr < len(grid[r_idx]) and grid[r_idx][col_ptr] is not None:
                col_ptr += 1
            rs = int(cell_tag.get("rowspan", 1))
            cs = int(cell_tag.get("colspan", 1))
            for dr in range(rs):
                while len(grid) <= r_idx + dr:
                    grid.append([])
                while len(grid[r_idx + dr]) < col_ptr + cs:
                    grid[r_idx + dr].append(None)
                for dc in range(cs):
                    grid[r_idx + dr][col_ptr + dc] = (
                        ("ORIGIN", cell_tag, rs, cs) if (dr == 0 and dc == 0) else ("SPAN", r_idx, col_ptr)
                    )
            col_ptr += cs
            max_cols = max(max_cols, col_ptr)

    num_rows = len(grid)
    tbl = doc.add_table(rows=num_rows, cols=max_cols)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_width_mm(tbl, 184.0)

    if is_meta:
        _set_table_borders(
            tbl,
            top=("single", 4, HEX_BORDER),
            bottom=("single", 4, HEX_BORDER),
            left=("single", 4, HEX_BORDER),
            right=("single", 4, HEX_BORDER),
            insideH=("single", 4, HEX_BORDER),
            insideV=("single", 4, HEX_BORDER),
        )
    else:
        _set_table_borders(
            tbl,
            top=("single", 10, HEX_MATCHA),
            bottom=("single", 10, HEX_MATCHA),
            left=("none", 0, "FFFFFF"),
            right=("none", 0, "FFFFFF"),
            insideH=("single", 4, HEX_BORDER),
            insideV=("none", 0, "FFFFFF"),
        )

    # Extract optional percentage widths from first header/body row
    col_widths_mm: list[float] | None = None
    if is_meta and max_cols == 4:
        col_widths_mm = [28.0, 64.0, 28.0, 64.0]
    else:
        first_tr = rows_html[0][0]
        first_cells = first_tr.find_all(["th", "td"], recursive=False)
        if len(first_cells) == max_cols:
            parsed_pcts: list[float] = []
            for fc in first_cells:
                st = str(fc.get("style", ""))
                m = re.search(r"width\s*:\s*([0-9.]+)%", st)
                if m:
                    parsed_pcts.append(float(m.group(1)))
            if len(parsed_pcts) == max_cols and sum(parsed_pcts) > 0:
                total_pct = sum(parsed_pcts)
                col_widths_mm = [184.0 * p / total_pct for p in parsed_pcts]

    for r_idx, (tr, is_header_row) in enumerate(rows_html):
        row = tbl.rows[r_idx]
        _set_row_cant_split(row)
        if is_header_row:
            _set_row_header(row)
        is_hl_row = "hl" in (tr.get("class") or [])

        for c_idx in range(max_cols):
            entry = grid[r_idx][c_idx]
            if not entry or entry[0] != "ORIGIN":
                continue
            _, cell_tag, rs, cs = entry
            w_cell = tbl.cell(r_idx, c_idx)
            if rs > 1 or cs > 1:
                w_cell = w_cell.merge(tbl.cell(r_idx + rs - 1, c_idx + cs - 1))

            if col_widths_mm and cs == 1:
                w_cell.width = Mm(col_widths_mm[c_idx])
            elif col_widths_mm and cs > 1:
                w_cell.width = Mm(sum(col_widths_mm[c_idx : c_idx + cs]))

            w_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            _set_cell_margins(w_cell, top=32, bottom=32, left=65, right=65)

            classes = set(cell_tag.get("class") or [])
            is_th = cell_tag.name.lower() == "th" or is_header_row
            is_meta_k = is_meta and "k" in classes

            if is_th or is_meta_k:
                _set_cell_shading(w_cell, HEX_HEADER)
            elif is_hl_row:
                _set_cell_shading(w_cell, HEX_MATCHA_TINT)

            if is_th and not is_meta:
                _set_cell_borders(w_cell, bottom=("single", 6, HEX_BORDER_DARK))

            p = w_cell.paragraphs[0]
            _disable_snap_to_grid(p)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if is_header_row or is_th:
                p.paragraph_format.keep_with_next = True
            font_sz = 8.4 if max_cols >= 7 else (8.8 if not is_meta else 8.8)
            p.paragraph_format.line_spacing = Pt(font_sz + 2.0)

            if is_th or "ctr" in classes:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif "num" in classes:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            txt_color = RGB_MATCHA_DARK if is_hl_row else RGB_INK
            _render_inline(
                p,
                cell_tag,
                size_pt=font_sz,
                color=txt_color,
                bold=(is_th or is_meta_k or is_hl_row),
            )

    spacer = doc.add_paragraph()
    _disable_snap_to_grid(spacer)
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(1.5)
    spacer.paragraph_format.line_spacing = Pt(1.5)


def _add_figure_block(doc: Document, tag: Tag) -> None:
    img_el = tag.find("img")
    cap_el = tag.find(class_="fig-cap")
    if img_el is not None:
        rel_src = str(img_el.get("src", ""))
        img_path = (REPORT_HTML.parent / rel_src).resolve()
        if img_path.exists():
            with Image.open(img_path) as im:
                px_w, px_h = im.size
            aspect = px_w / max(1, px_h)
            style_str = str(img_el.get("style", ""))
            max_h_mm = 39.5
            m_h = re.search(r"max-height\s*:\s*([0-9.]+)mm", style_str)
            if m_h:
                max_h_mm = float(m_h.group(1)) * 1.08
            max_w_mm = 176.0
            m_w = re.search(r"max-width\s*:\s*([0-9.]+)%", style_str)
            if m_w:
                max_w_mm = 180.0 * float(m_w.group(1)) / 100.0

            draw_w = max_w_mm
            draw_h = draw_w / aspect
            if draw_h > max_h_mm:
                draw_h = max_h_mm
                draw_w = draw_h * aspect

            p_img = doc.add_paragraph()
            _disable_snap_to_grid(p_img)
            p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_img.paragraph_format.space_before = Pt(1.5)
            p_img.paragraph_format.space_after = Pt(1.0)
            p_img.paragraph_format.keep_with_next = True
            p_img.add_run().add_picture(str(img_path), width=Mm(draw_w))

    if cap_el is not None:
        p_cap = doc.add_paragraph()
        _disable_snap_to_grid(p_cap)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(0)
        p_cap.paragraph_format.space_after = Pt(3)
        p_cap.paragraph_format.line_spacing = Pt(10.8)
        _render_inline(p_cap, cap_el, size_pt=8.6, color=RGB_MUTED)


def build_docx(html_path: Path = REPORT_HTML, out_path: Path = REPORT_DOCX) -> Path:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    body = soup.body
    if body is None:
        raise RuntimeError("Missing <body> in Technical_Report.html")

    doc = Document()

    # Configure A4 page setup & margins
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(9.5)
    section.bottom_margin = Mm(9.5)
    section.left_margin = Mm(12.5)
    section.right_margin = Mm(12.5)
    section.header_distance = Mm(4.5)
    section.footer_distance = Mm(4.5)

    # Header & dynamic page-number Footer
    hdr_p = section.header.paragraphs[0]
    hdr_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hdr_p.paragraph_format.space_after = Pt(2)
    _set_paragraph_borders(hdr_p, bottom=("single", 4, HEX_BORDER))
    hr = hdr_p.add_run("高等密碼學期末專題 — Disguise While Defense")
    hr.font.size = Pt(8.5)
    hr.font.color.rgb = RGB_MUTED
    _set_run_fonts(hr, FONT_BODY_LATIN, FONT_BODY_EA)

    ftr_p = section.footer.paragraphs[0]
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ftr_p.paragraph_format.space_before = Pt(2)
    _add_page_number_fields(ftr_p)

    # Normal style: A4, 12pt, single-spaced per course rubric
    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY_LATIN
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGB_INK
    rPr = normal.element.get_or_add_rPr()
    rFonts = OxmlElement("w:rFonts")
    rFonts.set(qn("w:ascii"), FONT_BODY_LATIN)
    rFonts.set(qn("w:hAnsi"), FONT_BODY_LATIN)
    rFonts.set(qn("w:eastAsia"), FONT_BODY_EA)
    rPr.insert(0, rFonts)

    # Walk top-level children in body
    for child in body.children:
        if not isinstance(child, Tag):
            continue
        classes = set(child.get("class") or [])
        tag_name = child.name.lower()

        if "page-break" in classes:
            # Allow natural Word flow to avoid half-blank overflow pages
            continue

        if "title-block" in classes:
            ct = child.find(class_="course-tag")
            if ct:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2)
                _render_inline(p, ct, size_pt=9.5, color=RGB_MATCHA, bold=True)
            zh = child.find(class_="report-title-zh")
            if zh:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = 1.12
                _render_inline(
                    p, zh, size_pt=14.5, color=RGB_INK, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
                )
            en = child.find(class_="report-title-en")
            if en:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4)
                _render_inline(
                    p, en, size_pt=9.2, color=RGB_MUTED, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, italic=True
                )
            meta_tbl = child.find("table", class_="meta-table")
            if meta_tbl:
                _add_html_table(doc, meta_tbl, is_meta=True)
            continue

        if "abstract-box" in classes:
            _add_callout_box(doc, child, fill_hex=HEX_BG, accent_hex=HEX_MATCHA, size_pt=10.5)
            continue

        if "callout-warn" in classes:
            _add_callout_box(doc, child, fill_hex=HEX_TERRACOTTA_TINT, accent_hex=HEX_TERRACOTTA, size_pt=10.2)
            continue

        if "callout-info" in classes:
            _add_callout_box(doc, child, fill_hex=HEX_MATCHA_TINT, accent_hex=HEX_MATCHA, size_pt=9.8)
            continue

        if "eq-box" in classes:
            _add_equation_box(doc, child)
            continue

        if "algo-box" in classes:
            _add_algo_box(doc, child)
            continue

        if "fig-block" in classes:
            _add_figure_block(doc, child)
            continue

        if tag_name == "h1":
            p = doc.add_paragraph()
            _disable_snap_to_grid(p)
            if child.get_text(strip=True).startswith("七、"):
                p.paragraph_format.page_break_before = True
            p.paragraph_format.space_before = Pt(4.5)
            p.paragraph_format.space_after = Pt(2.0)
            p.paragraph_format.line_spacing = Pt(16.0)
            p.paragraph_format.keep_with_next = True
            _set_paragraph_borders(
                p,
                left=("single", 18, HEX_MATCHA),
                bottom=("single", 6, HEX_BORDER),
            )
            _render_inline(
                p, child, size_pt=12.6, color=RGB_INK, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
            )
            continue

        if tag_name == "h2":
            p = doc.add_paragraph()
            _disable_snap_to_grid(p)
            p.paragraph_format.space_before = Pt(3.5)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = Pt(15.2)
            p.paragraph_format.keep_with_next = True
            _render_inline(
                p, child, size_pt=12.0, color=RGB_MATCHA, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
            )
            continue

        if tag_name == "p":
            p = doc.add_paragraph()
            _style_body_p(p, space_after=2.0, line_spacing_pt=14.9)
            _render_inline(p, child, size_pt=12.0)
            continue

        if tag_name in {"ul", "ol"}:
            is_refs = "refs" in classes
            items = child.find_all("li", recursive=False)
            if is_refs:
                # 2-column borderless table for compact IEEE-style References (mirrors 10-page PDF)
                mid = (len(items) + 1) // 2
                ref_tbl = doc.add_table(rows=1, cols=2)
                ref_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                ref_tbl.autofit = False
                _set_table_width_mm(ref_tbl, 184.0)
                _set_row_cant_split(ref_tbl.rows[0])
                _set_table_borders(
                    ref_tbl,
                    top=("none", 0, "FFFFFF"),
                    bottom=("none", 0, "FFFFFF"),
                    left=("none", 0, "FFFFFF"),
                    right=("none", 0, "FFFFFF"),
                    insideH=("none", 0, "FFFFFF"),
                    insideV=("none", 0, "FFFFFF"),
                )
                for col_i, subset in enumerate((items[:mid], items[mid:])):
                    cell = ref_tbl.cell(0, col_i)
                    cell.width = Mm(92.0)
                    _set_cell_margins(cell, top=10, bottom=10, left=0 if col_i == 0 else 75, right=75 if col_i == 0 else 0)
                    for j, li in enumerate(subset):
                        ref_num = j + 1 if col_i == 0 else mid + j + 1
                        p = cell.paragraphs[0] if j == 0 else cell.add_paragraph()
                        _disable_snap_to_grid(p)
                        p.paragraph_format.left_indent = Cm(0.55)
                        p.paragraph_format.first_line_indent = Cm(-0.55)
                        p.paragraph_format.space_before = Pt(0)
                        p.paragraph_format.space_after = Pt(1.2)
                        p.paragraph_format.line_spacing = Pt(9.8)
                        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                        prefix = p.add_run(f"[{ref_num}] ")
                        prefix.font.size = Pt(7.8)
                        prefix.font.color.rgb = RGB_MATCHA
                        prefix.bold = True
                        _set_run_fonts(prefix, FONT_BODY_LATIN, FONT_BODY_EA)
                        _render_inline(p, li, size_pt=7.8, color=RGB_INK)
            else:
                for idx, li in enumerate(items, start=1):
                    p = doc.add_paragraph()
                    p.paragraph_format.left_indent = Cm(0.52)
                    p.paragraph_format.first_line_indent = Cm(-0.32)
                    _style_body_p(p, space_after=1.8, line_spacing_pt=14.9)
                    marker = f"{idx}. " if tag_name == "ol" else "• "
                    mr = p.add_run(marker)
                    mr.font.size = Pt(12.0)
                    mr.font.color.rgb = RGB_MATCHA
                    mr.bold = True
                    _set_run_fonts(mr, FONT_BODY_LATIN, FONT_BODY_EA)
                    _render_inline(p, li, size_pt=12.0, color=RGB_INK)
            continue

        if tag_name == "table":
            _add_html_table(doc, child, is_meta=False)
            continue

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"Generated Word technical report: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    build_docx()
