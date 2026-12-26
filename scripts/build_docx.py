"""Generate a publication-grade, Japanese Minimalist Editorial Word (.docx)
technical report directly from report/Technical_Report.html.

Typography & layout features:
  - A4 (210x297 mm), 12 pt body, true single-spaced rhythm (snapToGrid=0)
  - Native Word Heading 1 / Heading 2 styles (supports Navigation Pane & TOC)
  - Native CJK typography: kinsoku, optical punctuation, ZH/EN auto-spacing
  - Fixed-width editorial three-line tables with repeating headers & merged cells
  - Subtle hairline-framed 180-DPI figures with cantSplit caption binding
  - Balanced 2-column IEEE-style References & dynamic Word page-number footer
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Mm, Pt, RGBColor
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REPORT_HTML = ROOT / "report" / "Technical_Report.html"
REPORT_DOCX = ROOT / "report" / "Technical_Report.docx"

# Japanese Minimalist Editorial Palette
HEX_BG = "F8F6F2"
HEX_PAPER = "FCFBF9"
HEX_HEADER = "F4F1EA"
HEX_CODE_BG = "F2EFE9"
HEX_BORDER = "E5E0D8"
HEX_BORDER_DARK = "9C968C"
HEX_MATCHA = "4E6B56"
HEX_MATCHA_TINT = "EEF3EF"
HEX_TERRACOTTA = "B36347"
HEX_TERRACOTTA_TINT = "F8EFEA"

RGB_INK = RGBColor(0x22, 0x22, 0x22)
RGB_MUTED = RGBColor(0x66, 0x62, 0x5C)
RGB_MATCHA = RGBColor(0x4E, 0x6B, 0x56)
RGB_MATCHA_DARK = RGBColor(0x2E, 0x47, 0x35)

FONT_BODY_EA = "標楷體"
FONT_BODY_LATIN = "Times New Roman"
FONT_SERIF_EA = "標楷體"
FONT_SERIF_LATIN = "Times New Roman"
FONT_MONO = "Consolas"
FONT_MATH = "Cambria Math"

CONTENT_WIDTH_MM = 185.0


def _mm_to_dxa(mm: float) -> int:
    return int(round(mm * 56.6929))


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


def _set_run_letter_spacing(run: Any, twips: int) -> None:
    rPr = run._r.get_or_add_rPr()
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:val"), str(twips))
    rPr.append(sp)


def _set_run_shading(run: Any, fill_hex: str) -> None:
    rPr = run._r.get_or_add_rPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    rPr.append(shd)


def _enable_cjk_typography(p: Any) -> None:
    """Apply native Word CJK typesetting rules and disable inflated East Asian grid snap."""
    pPr = p._p.get_or_add_pPr()
    for tag_name, val in (
        ("w:snapToGrid", "0"),
        ("w:kinsoku", "1"),
        ("w:overflowPunct", "1"),
        ("w:autoSpaceDE", "1"),
        ("w:autoSpaceDN", "1"),
    ):
        el = pPr.find(qn(tag_name))
        if el is None:
            el = OxmlElement(tag_name)
            pPr.append(el)
        el.set(qn("w:val"), val)


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def _set_cell_width_mm(cell: Any, width_mm: float) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcW = tcPr.find(qn("w:tcW"))
    if tcW is None:
        tcW = OxmlElement("w:tcW")
        tcPr.append(tcW)
    tcW.set(qn("w:w"), str(_mm_to_dxa(width_mm)))
    tcW.set(qn("w:type"), "dxa")


def _set_cell_margins(cell: Any, top: int = 42, bottom: int = 42, left: int = 85, right: int = 85) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def _set_cell_borders(cell: Any, **borders: tuple[str, int, str]) -> None:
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


def _set_table_fixed_width(table: Any, width_mm: float = CONTENT_WIDTH_MM) -> None:
    tblPr = table._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:w"), str(_mm_to_dxa(width_mm)))
    tblW.set(qn("w:type"), "dxa")

    tblLayout = tblPr.find(qn("w:tblLayout"))
    if tblLayout is None:
        tblLayout = OxmlElement("w:tblLayout")
        tblPr.append(tblLayout)
    tblLayout.set(qn("w:type"), "fixed")


def _set_row_cant_split(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))


def _set_row_header(row: Any) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))


def _set_paragraph_borders(p: Any, space: int = 4, **borders: tuple[str, int, str]) -> None:
    pPr = p._p.get_or_add_pPr()
    pBdr = OxmlElement("w:pBdr")
    for side, (val, sz, color) in borders.items():
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), val)
        el.set(qn("w:sz"), str(sz))
        el.set(qn("w:space"), str(space))
        el.set(qn("w:color"), color)
        pBdr.append(el)
    pPr.append(pBdr)


def _add_spacer(doc: Document, pt: float = 1.5) -> None:
    sp = doc.add_paragraph()
    _enable_cjk_typography(sp)
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(pt)
    sp.paragraph_format.line_spacing = Pt(max(1.0, pt))


def _add_page_number_fields(paragraph: Any) -> None:
    def _field(instr: str) -> None:
        for ftype in ("begin", None, "separate", "end"):
            r = paragraph.add_run()
            r.font.size = Pt(8.5)
            r.font.color.rgb = RGB_MUTED
            _set_run_fonts(r, FONT_BODY_LATIN, FONT_BODY_EA)
            if ftype is None:
                it = OxmlElement("w:instrText")
                it.set(qn("xml:space"), "preserve")
                it.text = f" {instr} "
                r._r.append(it)
            else:
                fld = OxmlElement("w:fldChar")
                fld.set(qn("w:fldCharType"), ftype)
                r._r.append(fld)

    for text, field in (("第 ", "PAGE"), (" / ", "NUMPAGES"), (" 頁", None)):
        r = paragraph.add_run(text)
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGB_MUTED
        _set_run_fonts(r, FONT_BODY_LATIN, FONT_BODY_EA)
        if field:
            _field(field)


def _clean_text(s: str) -> str:
    return re.sub(r"[ \t\r\n]+", " ", s)


_MATH_TOKEN_RE = re.compile(
    r"([±×÷ΔΣαβγδεθκπτℝ←→⇔∀∇∈−≠≤≥·∞ℓ]+|"
    r"(?<![A-Za-z0-9_])(?:Pr|Adv|argmax|max|min|log)(?=\s*[\[\(_]|$))"
)
_INLINE_OP_ONLY_RE = re.compile(r"^[\s=<>+\-*/|,;:\[\](){}^~0-9.\u2026]+$")


def _add_math_run(
    paragraph: Any,
    txt: str,
    size_pt: float,
    color: RGBColor,
    bold: bool = False,
    italic: bool = False,
    sub: bool = False,
    sup: bool = False,
) -> None:
    run = paragraph.add_run(txt)
    run.bold = bold
    run.italic = italic
    run.font.subscript = sub
    run.font.superscript = sup
    run.font.color.rgb = color
    run.font.size = Pt(size_pt)
    _set_run_fonts(run, FONT_MATH, FONT_MATH)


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
    is_math: bool = False,
) -> None:
    if isinstance(node, NavigableString):
        txt = _clean_text(str(node))
        if not txt:
            return
        if is_code:
            # Allow clean line breaks after '/' in long paths/URLs so justified CJK lines never stretch
            if len(txt) >= 16 and "/" in txt:
                txt = txt.replace("/", "/\u200b")
            run = paragraph.add_run(txt)
            run.bold = bold
            run.italic = italic
            run.font.subscript = sub
            run.font.superscript = sup
            run.font.color.rgb = color
            run.font.size = Pt(max(7.6, size_pt - 2.0))
            _set_run_fonts(run, FONT_MONO, FONT_BODY_EA)
            _set_run_shading(run, HEX_CODE_BG)
            return

        if is_math or latin_font == FONT_MATH:
            _add_math_run(paragraph, txt, size_pt, color, bold=bold, italic=italic, sub=sub, sup=sup)
            return

        # Automatically style Greek/math symbols and adjacent pure-operator fragments in Cambria Math
        if _MATH_TOKEN_RE.search(txt):
            parts = _MATH_TOKEN_RE.split(txt)
            for idx_p, part in enumerate(parts):
                if not part:
                    continue
                if idx_p % 2 == 1:
                    _add_math_run(paragraph, part, size_pt, color, bold=bold, italic=italic, sub=sub, sup=sup)
                else:
                    run = paragraph.add_run(part)
                    run.bold = bold
                    run.italic = italic
                    run.font.subscript = sub
                    run.font.superscript = sup
                    run.font.color.rgb = color
                    run.font.size = Pt(size_pt)
                    _set_run_fonts(run, latin_font, ea_font)
            return

        # Pure math-operator connectors sitting right between math tags (e.g. " = ", " + ", " / 2")
        prev_sib = node.previous_sibling
        next_sib = node.next_sibling
        touches_math = (
            (isinstance(prev_sib, Tag) and prev_sib.name.lower() in {"i", "b", "sub", "sup"})
            or (isinstance(next_sib, Tag) and next_sib.name.lower() in {"i", "b", "sub", "sup"})
        )
        if touches_math and _INLINE_OP_ONLY_RE.match(txt) and any(ch in txt for ch in "=<>+-*/|[]{}()"):
            _add_math_run(paragraph, txt, size_pt, color, bold=bold, italic=italic, sub=sub, sup=sup)
            return

        run = paragraph.add_run(txt)
        run.bold = bold
        run.italic = italic
        run.font.subscript = sub
        run.font.superscript = sup
        run.font.color.rgb = color
        run.font.size = Pt(size_pt)
        _set_run_fonts(run, latin_font, ea_font)
        return

    if not isinstance(node, Tag):
        return

    name = node.name.lower()
    if name == "br":
        paragraph.add_run().add_break()
        return

    classes = set(node.get("class") or [])
    # In Technical_Report.html: <i>, <b>, <sub>, <sup>, and .math are exclusively math notation
    # (journal/paper titles use <em>; prose emphasis uses <strong>).
    n_math = is_math or name in {"i", "b", "sub", "sup"} or ("math" in classes)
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
            latin_font=FONT_MATH if n_math else latin_font,
            ea_font=FONT_MATH if n_math else ea_font,
            bold=n_bold,
            italic=n_italic,
            sub=n_sub,
            sup=n_sup,
            is_code=n_code,
            is_math=n_math,
        )


def _set_first_line_chars(p: Any, chars: float = 2.0, pt_per_char: float = 12.0) -> None:
    """Set native Word East Asian first-line indent (e.g. 2.0 chars -> firstLineChars=200, 24pt)."""
    pPr = p._p.get_or_add_pPr()
    ind = pPr.find(qn("w:ind"))
    if ind is None:
        ind = OxmlElement("w:ind")
        pPr.append(ind)
    ind.set(qn("w:firstLine"), str(int(round(chars * pt_per_char * 20))))
    ind.set(qn("w:firstLineChars"), str(int(round(chars * 100))))


def _style_body_p(
    p: Any,
    space_after: float = 2.0,
    space_before: float = 0.0,
    line_spacing_pt: float = 14.9,
    indent_chars: float = 0.0,
) -> None:
    _enable_cjk_typography(p)
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = Pt(line_spacing_pt)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if indent_chars > 0:
        _set_first_line_chars(p, chars=indent_chars, pt_per_char=12.0)


def _configure_styles(doc: Document) -> None:
    # Override Word docDefaults so no invisible Calibri fallback ever leaks into styles/PDF
    styles_el = doc.styles.element
    doc_defs = styles_el.find(qn("w:docDefaults"))
    if doc_defs is not None:
        rpr_def = doc_defs.find(qn("w:rPrDefault"))
        if rpr_def is not None:
            rpr = rpr_def.find(qn("w:rPr"))
            if rpr is None:
                rpr = OxmlElement("w:rPr")
                rpr_def.insert(0, rpr)
            rf = rpr.find(qn("w:rFonts"))
            if rf is None:
                rf = OxmlElement("w:rFonts")
                rpr.insert(0, rf)
            for attr in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
                if qn(f"w:{attr}") in rf.attrib:
                    del rf.attrib[qn(f"w:{attr}")]
            rf.set(qn("w:ascii"), FONT_BODY_LATIN)
            rf.set(qn("w:hAnsi"), FONT_BODY_LATIN)
            rf.set(qn("w:eastAsia"), FONT_BODY_EA)
            rf.set(qn("w:cs"), FONT_BODY_LATIN)

    normal = doc.styles["Normal"]
    normal.font.name = FONT_BODY_LATIN
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGB_INK
    rPr = normal.element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:ascii"), FONT_BODY_LATIN)
    rFonts.set(qn("w:hAnsi"), FONT_BODY_LATIN)
    rFonts.set(qn("w:eastAsia"), FONT_BODY_EA)

    # Native Word Heading 1 & Heading 2 (enables Navigation Pane & TOC)
    for style_name, sz, color, before, after in (
        ("Heading 1", 12.6, RGB_INK, 5.0, 2.2),
        ("Heading 2", 12.0, RGB_MATCHA, 3.8, 1.6),
    ):
        st = doc.styles[style_name]
        st.font.name = FONT_SERIF_LATIN
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.keep_with_next = True
        srPr = st.element.get_or_add_rPr()
        srFonts = srPr.find(qn("w:rFonts"))
        if srFonts is None:
            srFonts = OxmlElement("w:rFonts")
            srPr.insert(0, srFonts)
        srFonts.set(qn("w:ascii"), FONT_SERIF_LATIN)
        srFonts.set(qn("w:hAnsi"), FONT_SERIF_LATIN)
        srFonts.set(qn("w:eastAsia"), FONT_SERIF_EA)


def _add_callout_box(
    doc: Document,
    tag: Tag,
    fill_hex: str,
    accent_hex: str,
    size_pt: float = 10.4,
) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_fixed_width(tbl, CONTENT_WIDTH_MM)
    _set_row_cant_split(tbl.rows[0])
    cell = tbl.cell(0, 0)
    _set_cell_width_mm(cell, CONTENT_WIDTH_MM)
    _set_cell_shading(cell, fill_hex)
    _set_cell_margins(cell, top=65, bottom=65, left=135, right=110)
    _set_cell_borders(
        cell,
        top=("single", 4, HEX_BORDER),
        bottom=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
        left=("single", 20, accent_hex),
    )

    p_nodes = [c for c in tag.children if isinstance(c, Tag) and c.name == "p"]
    ls_pt = size_pt + 2.3
    if p_nodes:
        for i, p_node in enumerate(p_nodes):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            _style_body_p(p, space_after=2.0 if i < len(p_nodes) - 1 else 0.0, line_spacing_pt=ls_pt)
            _render_inline(p, p_node, size_pt=size_pt)
    else:
        groups: list[list[Any]] = [[]]
        for c in tag.children:
            if isinstance(c, Tag) and c.name.lower() == "br":
                groups.append([])
            else:
                groups[-1].append(c)
        groups = [g for g in groups if any((isinstance(x, Tag) or str(x).strip()) for x in g)]
        for i, grp in enumerate(groups):
            p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
            _style_body_p(p, space_after=2.0 if i < len(groups) - 1 else 0.0, line_spacing_pt=ls_pt)
            if i == 0 and len(groups) > 1:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            for node in grp:
                _render_inline(p, node, size_pt=size_pt)

    _add_spacer(doc, 1.6)


_OMML_NS = (
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
)


def _omml_escape(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _mr(text: str, style: str = "i", sz: int = 21) -> str:
    """OMML math run in Cambria Math (style: 'i'=italic var, 'p'=upright, 'b'=bold upright)."""
    sty_xml = "" if style == "i" else f'<m:rPr><m:sty m:val="{style}"/></m:rPr>'
    return (
        f"<m:r>{sty_xml}"
        f'<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math" '
        f'w:eastAsia="Cambria Math" w:cs="Cambria Math"/>'
        f'<w:color w:val="222222"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/></w:rPr>'
        f'<m:t xml:space="preserve">{_omml_escape(text)}</m:t></m:r>'
    )


def _msub(base: str, sub: str) -> str:
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def _msup(base: str, sup: str) -> str:
    return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"


def _mfrac(num: str, den: str) -> str:
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def _mlim(op: str, lim: str) -> str:
    return f"<m:limLow><m:e>{op}</m:e><m:lim>{lim}</m:lim></m:limLow>"


def _mdelim(inner: str, beg: str = "(", end: str = ")") -> str:
    return f'<m:d><m:dPr><m:begChr m:val="{_omml_escape(beg)}"/><m:endChr m:val="{_omml_escape(end)}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def _build_native_omml(num_text: str) -> Any | None:
    """Return a native Microsoft Word OMML <m:oMath> element for Eq. (1)-(5)."""
    s_th = _msub(_mr("s"), _mr("threshold", "p"))
    s_min = _msub(_mr("s"), _mr("min", "p"))
    s_max = _msub(_mr("s"), _mr("max", "p"))
    a_ed = _msub(_mr("a"), _mr("e,d", "p"))
    a_ea = _msub(_mr("a"), _mr("e,a", "p"))
    A_ed = _msub(_mr("A"), _mr("e,d", "p"))
    A_ea = _msub(_mr("A"), _mr("e,a", "p"))
    pi_d = _msup(_mr("π"), _mr("d", "p"))
    Q_mat = _mr("Q", "b")
    Q_ij = _msub(Q_mat, a_ed + _mr(",", "p") + a_ea)

    if num_text == "(1)":
        f1 = _mfrac(s_th + _mr(" − ", "p") + _mr("s"), s_th + _mr(" − ", "p") + s_min)
        c1 = _mr("if ", "p") + _mr("s") + _mr(" < ", "p") + s_th
        f2 = _mfrac(s_th + _mr(" − ", "p") + _mr("s"), s_max + _mr(" − ", "p") + s_th)
        c2 = _mr("if ", "p") + _mr("s") + _mr(" ≥ ", "p") + s_th
        cases = (
            '<m:m><m:mPr><m:rSpRule m:val="3"/><m:rSp m:val="120"/>'
            '<m:mcs><m:mc><m:mcPr><m:count m:val="2"/><m:mcJc m:val="left"/></m:mcPr></m:mc></m:mcs></m:mPr>'
            f"<m:mr><m:e>{f1}</m:e><m:e>{_mr('  ', 'p')}{c1}</m:e></m:mr>"
            f"<m:mr><m:e>{f2}</m:e><m:e>{_mr('  ', 'p')}{c2}</m:e></m:mr>"
            "</m:m>"
        )
        body = _mr("R") + _mr(" = ", "p") + _mdelim(cases, beg="{", end="")
    elif num_text == "(2)":
        max_op = _mlim(_mr("max", "p"), pi_d + _mr("∈", "p") + _mr("PD", "p") + _mdelim(A_ed))
        min_op = _mlim(_mr("min", "p"), a_ea + _mr("∈", "p") + A_ea)
        summand = pi_d + _mdelim(a_ed) + _mr(" ", "p") + Q_ij
        nary = (
            '<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/><m:supHide m:val="1"/></m:naryPr>'
            f"<m:sub>{a_ed}</m:sub><m:sup/><m:e>{summand}</m:e></m:nary>"
        )
        body = _mr("V") + _mr(" = ", "p") + max_op + _mr(" ", "p") + min_op + _mr(" ", "p") + nary
    elif num_text == "(3)":
        lhs = Q_ij
        rhs = (
            _mdelim(_mr("1", "p") + _mr(" − ", "p") + _mr("β"))
            + Q_ij
            + _mr(" + ", "p")
            + _mr("β")
            + _mdelim(_mr("R") + _mr(" + ", "p") + _mr("γ") + _mr("V"))
        )
        decay = _mr("β") + _mr(" ← ", "p") + _mr("ε") + _mr("β")
        body = lhs + _mr(" ← ", "p") + rhs + _mr(",    ", "p") + decay
    elif num_text == "(4)":
        pi_th = _msub(_mr("π"), _mr("θ"))
        a_si = _msub(_mr("a"), _mr("s,i", "p"))
        R_i = _msub(_mr("R"), _mr("i"))
        log_term = _mr("log ", "p") + pi_th + _mdelim(a_si + _mr(" | ", "p") + _mr("sample", "p"))
        grad = _msub(_mr("∇", "p"), _mr("θ"))
        ascent = _mr("θ") + _mr(" ← ", "p") + _mr("θ") + _mr(" + ", "p") + _mr("α") + grad + log_term + _mr(" ", "p") + R_i
        min_loss = _mlim(_mr("min", "p"), _mr("θ")) + _mr(" −", "p") + log_term + _mr(" · ", "p") + R_i
        body = ascent + _mr("   ⇔   ", "p") + min_loss
    elif num_text == "(5)":
        pi_i = _msup(_mr("π"), _mr("i"))
        pi_mi = _msup(_mr("π"), _mr("−", "p") + _mr("i"))
        pi_i_star = _msup(_mdelim(pi_i), _mr("*", "p"))
        pi_mi_star = _msup(_mdelim(pi_mi), _mr("*", "p"))
        lhs = _msub(_mr("R"), pi_i_star + _mr(",", "p") + pi_mi_star)
        rhs = _msub(_mr("R"), pi_i + _mr(",", "p") + pi_mi_star)
        N_set = _mdelim(_msub(_mr("N"), _mr("a", "p")) + _mr(", ", "p") + _msub(_mr("N"), _mr("d", "p")), beg="{", end="}")
        cond = _mr("∀", "p") + _mr("i") + _mr(" ∈ ", "p") + N_set
        body = lhs + _mr(" ≥ ", "p") + rhs + _mr(",    ", "p") + cond
    else:
        return None

    return parse_xml(f"<m:oMath {_OMML_NS}>{body}</m:oMath>")


def _add_equation_box(doc: Document, tag: Tag) -> None:
    spans = tag.find_all("span", recursive=False)
    formula_node = spans[0] if spans else tag
    num_text = spans[1].get_text(strip=True) if len(spans) > 1 else ""

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_fixed_width(tbl, CONTENT_WIDTH_MM)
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
    _set_cell_width_mm(c0, 169.0)
    _set_cell_width_mm(c1, 16.0)
    for c in (c0, c1):
        _set_cell_shading(c, HEX_BG)
        _set_cell_margins(c, top=36, bottom=36, left=75, right=75)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p0 = c0.paragraphs[0]
    _enable_cjk_typography(p0)
    p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p0.paragraph_format.space_before = Pt(0)
    p0.paragraph_format.space_after = Pt(0)
    omml_el = _build_native_omml(num_text)
    if omml_el is not None:
        p0._p.append(omml_el)
    else:
        p0.paragraph_format.line_spacing = Pt(13.5)
        _render_inline(p0, formula_node, size_pt=10.5, latin_font=FONT_MATH, ea_font=FONT_MATH, is_math=True)

    p1 = c1.paragraphs[0]
    _enable_cjk_typography(p1)
    p1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p1.paragraph_format.space_before = Pt(0)
    p1.paragraph_format.space_after = Pt(0)
    r = p1.add_run(num_text)
    r.font.size = Pt(9.8)
    r.font.color.rgb = RGB_MUTED
    _set_run_fonts(r, FONT_MATH, FONT_MATH)

    _add_spacer(doc, 1.4)


def _add_algo_box(doc: Document, tag: Tag) -> None:
    title_el = tag.find(class_="algo-title")
    pre_el = tag.find("pre")

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_fixed_width(tbl, CONTENT_WIDTH_MM)
    _set_row_cant_split(tbl.rows[0])
    cell = tbl.cell(0, 0)
    _set_cell_width_mm(cell, CONTENT_WIDTH_MM)
    _set_cell_shading(cell, HEX_BG)
    _set_cell_margins(cell, top=55, bottom=55, left=110, right=95)
    _set_cell_borders(
        cell,
        top=("single", 12, HEX_MATCHA),
        bottom=("single", 8, HEX_MATCHA),
        left=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
    )

    p_title = cell.paragraphs[0]
    _enable_cjk_typography(p_title)
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(3)
    _set_paragraph_borders(p_title, space=3, bottom=("single", 4, HEX_BORDER))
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
        _enable_cjk_typography(p_code)
        p_code.paragraph_format.space_before = Pt(1.5)
        p_code.paragraph_format.space_after = Pt(0)
        p_code.paragraph_format.line_spacing = Pt(10.0)
        algo_txt = pre_el.get_text()
        parts = _MATH_TOKEN_RE.split(algo_txt)
        for idx_p, part in enumerate(parts):
            if not part:
                continue
            run = p_code.add_run(part)
            run.font.size = Pt(8.0)
            run.font.color.rgb = RGB_INK
            if idx_p % 2 == 1:
                _set_run_fonts(run, FONT_MATH, FONT_MATH)
            else:
                _set_run_fonts(run, FONT_MONO, FONT_BODY_EA)

    _add_spacer(doc, 1.5)


def _add_html_table(doc: Document, table_tag: Tag, is_meta: bool = False) -> None:
    caption_el = table_tag.find("caption")
    if caption_el is not None:
        p_cap = doc.add_paragraph()
        _enable_cjk_typography(p_cap)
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
    _set_table_fixed_width(tbl, CONTENT_WIDTH_MM)

    if is_meta:
        # Refined Japanese editorial horizontal-rule metadata strip (no heavy outer box)
        _set_table_borders(
            tbl,
            top=("single", 8, HEX_MATCHA),
            bottom=("single", 8, HEX_MATCHA),
            left=("none", 0, "FFFFFF"),
            right=("none", 0, "FFFFFF"),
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

    col_widths_mm: list[float] | None = None
    if is_meta and max_cols == 4:
        # Wide GitHub URL column so the full repository URL stays cleanly on one line
        col_widths_mm = [23.0, 77.0, 24.0, 61.0]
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
                col_widths_mm = [CONTENT_WIDTH_MM * p / total_pct for p in parsed_pcts]
        if col_widths_mm is None and max_cols == 9:
            col_widths_mm = [27.0, 23.0, 19.0, 19.0, 20.0, 18.0, 17.0, 21.0, 21.0]

    table_classes = set(table_tag.get("class") or [])
    keep_all_rows = "keep-together" in table_classes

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

            if col_widths_mm:
                w_mm = sum(col_widths_mm[c_idx : c_idx + cs])
                _set_cell_width_mm(w_cell, w_mm)

            w_cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            pad_v = 26 if keep_all_rows else 32
            _set_cell_margins(w_cell, top=pad_v, bottom=pad_v, left=60, right=60)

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
            _enable_cjk_typography(p)
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if is_header_row or is_th or (keep_all_rows and r_idx < num_rows - 1):
                p.paragraph_format.keep_with_next = True

            font_sz = 8.3 if max_cols >= 7 else (8.6 if is_meta else 8.8)
            p.paragraph_format.line_spacing = Pt(font_sz + 2.0)

            if is_th or "ctr" in classes:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            elif "num" in classes:
                p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            txt_color = RGB_MATCHA_DARK if is_hl_row else RGB_INK
            if is_meta and not is_meta_k and "github.com" in cell_tag.get_text():
                txt_color = RGB_MATCHA
            _render_inline(
                p,
                cell_tag,
                size_pt=font_sz,
                color=txt_color,
                bold=(is_th or is_meta_k or is_hl_row),
            )

    _add_spacer(doc, 1.5)


def _add_figure_block(doc: Document, tag: Tag) -> None:
    """Place figure and caption inside a clean hairline editorial card so they never split."""
    img_el = tag.find("img")
    cap_el = tag.find(class_="fig-cap")

    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_fixed_width(tbl, CONTENT_WIDTH_MM)
    _set_row_cant_split(tbl.rows[0])
    cell = tbl.cell(0, 0)
    _set_cell_width_mm(cell, CONTENT_WIDTH_MM)
    _set_cell_shading(cell, HEX_PAPER)
    _set_cell_margins(cell, top=48, bottom=42, left=80, right=80)
    _set_cell_borders(
        cell,
        top=("single", 4, HEX_BORDER),
        bottom=("single", 4, HEX_BORDER),
        left=("single", 4, HEX_BORDER),
        right=("single", 4, HEX_BORDER),
    )

    p_img = cell.paragraphs[0]
    _enable_cjk_typography(p_img)
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(0)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True

    if img_el is not None:
        rel_src = str(img_el.get("src", ""))
        img_path = (REPORT_HTML.parent / rel_src).resolve()
        if img_path.exists():
            with Image.open(img_path) as im:
                px_w, px_h = im.size
            aspect = px_w / max(1, px_h)
            style_str = str(img_el.get("style", ""))
            max_h_mm = 38.5
            m_h = re.search(r"max-height\s*:\s*([0-9.]+)mm", style_str)
            if m_h:
                max_h_mm = float(m_h.group(1)) * 1.06
            max_w_mm = 172.0
            m_w = re.search(r"max-width\s*:\s*([0-9.]+)%", style_str)
            if m_w:
                max_w_mm = 174.0 * float(m_w.group(1)) / 100.0

            draw_w = max_w_mm
            draw_h = draw_w / aspect
            if draw_h > max_h_mm:
                draw_h = max_h_mm
                draw_w = draw_h * aspect
            p_img.add_run().add_picture(str(img_path), width=Mm(draw_w))

    if cap_el is not None:
        p_cap = cell.add_paragraph()
        _enable_cjk_typography(p_cap)
        p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_cap.paragraph_format.space_before = Pt(1.5)
        p_cap.paragraph_format.space_after = Pt(0)
        p_cap.paragraph_format.line_spacing = Pt(10.8)
        _render_inline(p_cap, cap_el, size_pt=8.5, color=RGB_MUTED)

    _add_spacer(doc, 2.0)


def build_docx(html_path: Path = REPORT_HTML, out_path: Path = REPORT_DOCX) -> Path:
    soup = BeautifulSoup(html_path.read_text(encoding="utf-8"), "html.parser")
    body = soup.body
    if body is None:
        raise RuntimeError("Missing <body> in Technical_Report.html")

    doc = Document()
    _configure_styles(doc)

    # A4 page setup & clean editorial margins
    section = doc.sections[0]
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    section.top_margin = Mm(9.5)
    section.bottom_margin = Mm(9.5)
    section.left_margin = Mm(12.5)
    section.right_margin = Mm(12.5)
    section.header_distance = Mm(4.5)
    section.footer_distance = Mm(4.5)

    # Editorial running header via 2-column borderless table (100% flush-right across Word/LibreOffice/Docs)
    hdr_p0 = section.header.paragraphs[0]
    hdr_p0.paragraph_format.space_before = Pt(0)
    hdr_p0.paragraph_format.space_after = Pt(0)
    hdr_p0.paragraph_format.line_spacing = Pt(1)
    htbl = section.header.add_table(rows=1, cols=2, width=Mm(CONTENT_WIDTH_MM))
    htbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    htbl.autofit = False
    _set_table_fixed_width(htbl, CONTENT_WIDTH_MM)
    _set_table_borders(
        htbl,
        top=("none", 0, "FFFFFF"),
        bottom=("single", 4, HEX_BORDER),
        left=("none", 0, "FFFFFF"),
        right=("none", 0, "FFFFFF"),
        insideH=("none", 0, "FFFFFF"),
        insideV=("none", 0, "FFFFFF"),
    )
    hc0, hc1 = htbl.cell(0, 0), htbl.cell(0, 1)
    _set_cell_width_mm(hc0, 75.0)
    _set_cell_width_mm(hc1, CONTENT_WIDTH_MM - 75.0)
    for hc in (hc0, hc1):
        _set_cell_margins(hc, top=0, bottom=28, left=0, right=0)
    hp_l = hc0.paragraphs[0]
    _enable_cjk_typography(hp_l)
    hp_l.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hp_l.paragraph_format.space_after = Pt(0)
    hr_l = hp_l.add_run("高等密碼學期末專題技術報告")
    hr_l.font.size = Pt(8.2)
    hr_l.font.color.rgb = RGB_MUTED
    _set_run_fonts(hr_l, FONT_BODY_LATIN, FONT_BODY_EA)
    hp_r = hc1.paragraphs[0]
    _enable_cjk_typography(hp_r)
    hp_r.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hp_r.paragraph_format.space_after = Pt(0)
    hr_r = hp_r.add_run("Disguise While Defense · 邱冠穎 (P1569852)")
    hr_r.font.size = Pt(8.2)
    hr_r.font.color.rgb = RGB_MUTED
    _set_run_fonts(hr_r, FONT_SERIF_LATIN, FONT_BODY_EA)

    # Editorial running footer with hairline top rule & dynamic page number
    ftr_p = section.footer.paragraphs[0]
    _enable_cjk_typography(ftr_p)
    ftr_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ftr_p.paragraph_format.space_before = Pt(2)
    _set_paragraph_borders(ftr_p, space=3, top=("single", 4, HEX_BORDER))
    _add_page_number_fields(ftr_p)

    for child in body.children:
        if not isinstance(child, Tag):
            continue
        classes = set(child.get("class") or [])
        tag_name = child.name.lower()

        if "page-break" in classes:
            continue

        if "title-block" in classes:
            ct = child.find(class_="course-tag")
            if ct:
                p = doc.add_paragraph()
                _enable_cjk_typography(p)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(2.5)
                _set_paragraph_borders(p, space=4, top=("single", 12, HEX_MATCHA))
                r = p.add_run(ct.get_text(strip=True))
                r.font.size = Pt(9.2)
                r.font.color.rgb = RGB_MATCHA
                r.bold = True
                _set_run_fonts(r, FONT_BODY_LATIN, FONT_BODY_EA)
                _set_run_letter_spacing(r, 16)
            zh = child.find(class_="report-title-zh")
            if zh:
                p = doc.add_paragraph()
                _enable_cjk_typography(p)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.space_after = Pt(2)
                p.paragraph_format.line_spacing = Pt(18.5)
                _render_inline(
                    p, zh, size_pt=14.5, color=RGB_INK, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
                )
            en = child.find(class_="report-title-en")
            if en:
                p = doc.add_paragraph()
                _enable_cjk_typography(p)
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = Pt(11.8)
                _render_inline(
                    p, en, size_pt=9.2, color=RGB_MUTED, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, italic=True
                )
            meta_tbl = child.find("table", class_="meta-table")
            if meta_tbl:
                _add_html_table(doc, meta_tbl, is_meta=True)
            continue

        if "abstract-box" in classes:
            _add_callout_box(doc, child, fill_hex=HEX_BG, accent_hex=HEX_MATCHA, size_pt=10.3)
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
            p = doc.add_paragraph(style="Heading 1")
            _enable_cjk_typography(p)
            if child.get_text(strip=True).startswith("七、"):
                p.paragraph_format.page_break_before = True
            p.paragraph_format.line_spacing = Pt(16.0)
            _set_paragraph_borders(
                p,
                space=4,
                left=("single", 18, HEX_MATCHA),
                bottom=("single", 6, HEX_BORDER),
            )
            _render_inline(
                p, child, size_pt=12.6, color=RGB_INK, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
            )
            continue

        if tag_name == "h2":
            p = doc.add_paragraph(style="Heading 2")
            _enable_cjk_typography(p)
            p.paragraph_format.line_spacing = Pt(15.2)
            _render_inline(
                p, child, size_pt=12.0, color=RGB_MATCHA, latin_font=FONT_SERIF_LATIN, ea_font=FONT_SERIF_EA, bold=True
            )
            continue

        if tag_name == "p":
            p = doc.add_paragraph()
            style_str = str(child.get("style", ""))
            m_fs = re.search(r"font-size\s*:\s*([0-9.]+)pt", style_str)
            if m_fs:
                fs = float(m_fs.group(1))
                _style_body_p(p, space_after=2.0, line_spacing_pt=fs + 2.4, indent_chars=0.0)
                _render_inline(p, child, size_pt=fs, color=RGB_MUTED)
            else:
                _style_body_p(p, space_after=2.0, line_spacing_pt=14.9, indent_chars=2.0)
                _render_inline(p, child, size_pt=12.0)
            continue

        if tag_name in {"ul", "ol"}:
            is_refs = "refs" in classes
            items = child.find_all("li", recursive=False)
            if is_refs:
                mid = (len(items) + 1) // 2
                ref_tbl = doc.add_table(rows=1, cols=2)
                ref_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                ref_tbl.autofit = False
                _set_table_fixed_width(ref_tbl, CONTENT_WIDTH_MM)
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
                    _set_cell_width_mm(cell, CONTENT_WIDTH_MM / 2.0)
                    _set_cell_margins(cell, top=10, bottom=10, left=0 if col_i == 0 else 80, right=80 if col_i == 0 else 0)
                    for j, li in enumerate(subset):
                        ref_num = j + 1 if col_i == 0 else mid + j + 1
                        p = cell.paragraphs[0] if j == 0 else cell.add_paragraph()
                        _enable_cjk_typography(p)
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
                    # Align bullet/number marker cleanly at 2 Chinese characters (0.85 cm) with hanging indent
                    p.paragraph_format.left_indent = Cm(1.27)
                    p.paragraph_format.first_line_indent = Cm(-0.42)
                    _style_body_p(p, space_after=1.8, line_spacing_pt=14.9, indent_chars=0.0)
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
    print(f"Generated beautified Word technical report: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


if __name__ == "__main__":
    build_docx()
