"""Export Word (.docx) and PDF (.pdf) builds of manuscript Markdown sources
with embedded figures and formatted tables.

Usage:
    python scripts/manuscript/export_manuscript_docx_pdf.py
"""
from pathlib import Path
import os
import re
import shutil
import subprocess
import tempfile
import docx
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_ORIENT, WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ROOT
MS_DIR = ROOT / "manuscript"
FIG_DIR = MS_DIR / "figures"

MAIN_FIG_MAP = {
    1: FIG_DIR / "Fig1_Audit_Framework_and_PanAtlas.png",
    2: FIG_DIR / "Fig2_Three_Mechanisms_and_CopyNumber_Dosage.png",
    3: FIG_DIR / "Fig3_VisiumHD_TissueROI_and_Disjoint_Colocalization.png",
    4: FIG_DIR / "Fig4_Clinical_Consequences_TCGA_IMvigor210_TIDE.png",
    5: FIG_DIR / "Fig5_Orthogonal_Validation_and_Posterior_Weighting.png",
    6: FIG_DIR / "Fig6_Brain_DLPFC_NonOncology_Validation.png",
}

ED_FIG_MAP = {
    1: FIG_DIR / "ExtendedData_Fig1_Lymphoma_Sarcoma_Spatial2026.png",
    2: FIG_DIR / "ExtendedData_Fig2_xCell_Spillover_and_11Fine_VisiumHD.png",
    3: FIG_DIR / "ExtendedData_Fig3_IMvigor210_vs_TCGA_Replication.png",
    4: FIG_DIR / "ExtendedData_Fig4_Pareto_Ablation_and_SpikeIn.png",
    5: FIG_DIR / "ExtendedData_Fig5_4FoldLOCO_MCMC_and_Fine12_BayesPrism.png",
    6: FIG_DIR / "ExtendedData_Fig6_CausalSCNA_PDO_and_PosteriorWeighting.png",
    7: FIG_DIR / "ExtendedData_Fig7_PanCancer_Proteomics_and_Xenium5K.png",
    8: FIG_DIR / "ExtendedData_Fig8_Unseen54_RealBulk_and_Hierarchical_Fine12.png",
    9: FIG_DIR / "ExtendedData_Fig9_Gavish2023_41MPs_Decomposition_and_Stripping.png",
    10: FIG_DIR / "ExtendedData_Fig10_HeldOut_2020_2026_StressTest_and_OverlapCI.png",
    11: FIG_DIR / "Supplementary_Fig11_GatedRecovery_LOCO_BayesPrism_and_ICB6.png",
}

CODE_PAT = re.compile(
    r"(\.(R|py|tsv|csv|rds|pkl|gz|txt|md|pdf|png)\b|[A-Za-z_][A-Za-z0-9_.-]*/[A-Za-z0-9_.-]+|::|__|\(\)|echoaudit|pytest|statsmodels|Seurat|NMFpredict|calculate_recovery_significance|averge_FC_marker_genes|posneg|scale_rows|FLAGGED_|RETAINED_|RESCUED_|GRADE_|EXEMPT_|Model\d|OS_Z_|DSS_Z_|DepMap4|OmicsCN|OmicsAbs|OmicsExpr|DATA_MANIFEST|Supplemental|Table_S\d)"
)


def compress_citation_nums(nums):
    """Format list of integer citation numbers into compact Nature-style ranges, e.g. [1,2,3,4,28] -> '1–4,28'."""
    uniq = sorted(set(nums))
    if not uniq:
        return ""
    ranges = []
    start = prev = uniq[0]
    for n in uniq[1:]:
        if n == prev + 1:
            prev = n
        else:
            ranges.append(f"{start}–{prev}" if prev >= start + 2 else (f"{start},{prev}" if prev == start + 1 else f"{start}"))
            start = prev = n
    ranges.append(f"{start}–{prev}" if prev >= start + 2 else (f"{start},{prev}" if prev == start + 1 else f"{start}"))
    return ",".join(ranges)


def preprocess_markdown(md_text: str, fig_map: dict, is_supp: bool = False) -> str:
    """Clean Markdown into Pandoc-ready Nature publication source with embedded figures."""
    # 1. Convert consecutive citation clusters `[^1][^2][^3]` -> Pandoc superscript `^1–3^`
    def _repl_cites(m):
        nums = [int(x) for x in re.findall(r"\[\^(\d+)\]", m.group(0))]
        return f"^{compress_citation_nums(nums)}^"

    txt = re.sub(r"(?:\[\^\d+\])+", _repl_cites, md_text)

    # 1b. Convert HTML <sup>...</sup> and <sub>...</sub> to Pandoc native superscripts/subscripts
    # Keep \* escaped so Pandoc does not treat paired asterisks across authors as italic emphasis
    txt = re.sub(r"<sup>([^<]+)</sup>", lambda m: f"^{m.group(1)}^", txt)
    txt = re.sub(r"<sub>([^<]+)</sub>", lambda m: f"~{m.group(1)}~", txt)

    # 2. Smartly unwrap decorative backticks around plain numbers, percentages, and prose labels
    #    While preserving true code/file/identifier backticks.
    def _clean_tick(m):
        inner = m.group(1)
        if CODE_PAT.search(inner):
            return f"`{inner}`"
        return inner

    txt = re.sub(r"`([^`\n]+)`", _clean_tick, txt)

    # 3. Clean up unicode math arrows/symbols inside LaTeX math if any, and ensure clean display math spacing
    txt = txt.replace("\r\n", "\n")

    # 4. Embed figures cleanly right above each Figure Legend paragraph (standard manuscript review layout)
    lines = txt.splitlines()
    out_lines = []
    fig_pat = (
        re.compile(r"^\*\*(?:Supplementary|Extended Data) Figure (\d+)\s*\|")
        if is_supp
        else re.compile(r"^\*\*Figure (\d+)\s*\|")
    )
    from PIL import Image
    for line in lines:
        if is_supp and line.strip() in ("## Supplementary Figure Legends", "## Extended Data Figure Legends"):
            # Put page break BEFORE the section heading so it stays with Extended Data Figure 1 on page 2 (no orphan on page 1)
            out_lines.append("")
            out_lines.append("```{=openxml}")
            out_lines.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
            out_lines.append("```")
            out_lines.append("")
            out_lines.append(line)
            continue
        m = fig_pat.match(line.strip())
        if m:
            fnum = int(m.group(1))
            fpath = fig_map.get(fnum)
            if fpath and fpath.exists():
                # Insert clean page break before every Figure (except ED Fig 1 which already sits right under the page-broken ED Legends heading)
                if not (is_supp and fnum == 1):
                    out_lines.append("")
                    out_lines.append("```{=openxml}")
                    out_lines.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
                    out_lines.append("```")
                    out_lines.append("")
                with Image.open(fpath) as im:
                    iw, ih = im.size
                # Allow full-width crisp display for Main Figures (~143-165 mm wide) while keeping figure + legend on 1 page
                if is_supp:
                    max_w, max_h = 6.30, 4.65 if fnum == 1 else 4.72
                else:
                    max_w, max_h = 6.50, 5.60 if fnum == 3 else 5.95
                w_use = min(max_w, max_h * (iw / max(ih, 1)))
                p_posix = str(fpath).replace("\\", "/")
                out_lines.append(f"![]({p_posix}){{ width={w_use:.2f}in }}")
                out_lines.append("")
        out_lines.append(line)

    # 5. Remove standalone horizontal rules `---` in body so pandoc doesn't emit ugly gray boxes
    cleaned = []
    for ln in out_lines:
        if ln.strip() == "---":
            cleaned.append("")
        else:
            cleaned.append(ln)
    return "\n".join(cleaned)


def build_reference_docx(ref_path: Path, short_header: str, double_space: bool = False, line_numbers: bool = False):
    """Build a crisp Nature Methods-inspired Word style reference document."""
    doc = docx.Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.95)
        sec.right_margin = Inches(0.90)
        sec.different_first_page_header_footer = False

        if line_numbers:
            sectPr = sec._sectPr
            for child in list(sectPr):
                if child.tag == qn("w:lnNumType"):
                    sectPr.remove(child)
            sectPr.append(parse_xml(f'<w:lnNumType {nsdecls("w")} w:countBy="1" w:restart="continuous"/>'))

        # Subtle running header
        hdr = sec.header
        hp = hdr.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        hrun = hp.add_run(short_header)
        hrun.font.name = "Arial"
        hrun.font.size = Pt(8.0)
        hrun.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)

        # Page number in footer on all pages
        ftr = sec.footer
        fp = ftr.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r1 = fp.add_run("Page ")
        r1.font.name = "Arial"
        r1.font.size = Pt(8.5)
        r1.font.color.rgb = RGBColor(0x64, 0x74, 0x8B)
        fld = OxmlElement("w:fldSimple")
        fld.set(qn("w:instr"), "PAGE")
        fp._p.append(fld)

    body_ls = 2.0 if double_space else 1.22
    body_after = Pt(6.0) if double_space else Pt(5.5)

    # Base Normal style
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(10.5 if double_space else 10.0)
    normal.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
    normal.paragraph_format.line_spacing = body_ls
    normal.paragraph_format.space_after = body_after
    normal.paragraph_format.space_before = Pt(0)

    # Body Text / First Paragraph styles used by pandoc
    for sname in ["Body Text", "First Paragraph", "Compact"]:
        if sname not in doc.styles:
            st = doc.styles.add_style(sname, docx.enum.style.WD_STYLE_TYPE.PARAGRAPH)
            st.base_style = normal
        else:
            st = doc.styles[sname]
        st.font.name = "Arial"
        st.font.size = Pt(10.5 if double_space else 10.0)
        st.paragraph_format.line_spacing = body_ls
        st.paragraph_format.space_after = body_after

    # Heading 1 (Manuscript Title)
    h1 = doc.styles["Heading 1"]
    h1.font.name = "Arial"
    h1.font.size = Pt(15.5)
    h1.font.bold = True
    h1.font.color.rgb = RGBColor(0x0F, 0x17, 0x2A)
    h1.paragraph_format.space_before = Pt(0)
    h1.paragraph_format.space_after = Pt(8)
    h1.paragraph_format.line_spacing = 1.15

    # Heading 2 (Major sections: Abstract, Introduction, Results, Discussion, Online Methods, References)
    h2 = doc.styles["Heading 2"]
    h2.font.name = "Arial"
    h2.font.size = Pt(12.5)
    h2.font.bold = True
    h2.font.color.rgb = RGBColor(0x0F, 0x3D, 0x5E)
    h2.paragraph_format.space_before = Pt(14)
    h2.paragraph_format.space_after = Pt(5)
    h2.paragraph_format.keep_with_next = True

    # Heading 3 (Results subsections & Methods subheadings)
    h3 = doc.styles["Heading 3"]
    h3.font.name = "Arial"
    h3.font.size = Pt(10.8)
    h3.font.bold = True
    h3.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after = Pt(3.5)
    h3.paragraph_format.keep_with_next = True

    # Unmodified Char (inline code)
    if "Verbatim Char" not in doc.styles:
        vc = doc.styles.add_style("Verbatim Char", docx.enum.style.WD_STYLE_TYPE.CHARACTER)
    else:
        vc = doc.styles["Verbatim Char"]
    vc.font.name = "Consolas"
    vc.font.size = Pt(8.8)
    vc.font.color.rgb = RGBColor(0x0F, 0x3D, 0x5E)

    doc.save(ref_path)


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_cell_margins(cell, top=55, bottom=55, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcMar"):
            tcPr.remove(child)
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
        f'<w:left w:w="{left}" w:type="dxa"/>'
        f'<w:right w:w="{right}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def set_cell_borders(cell, top=None, bottom=None, left="none", right="none"):
    """Explicitly set OOXML cell-level borders (used for classic Nature three-line tables)."""
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcBorders"):
            tcPr.remove(child)
    parts = [f'<w:tcBorders {nsdecls("w")}>']
    for side, spec in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        if spec is None or spec == "none":
            parts.append(f'<w:{side} w:val="none" w:sz="0" w:space="0" w:color="auto"/>')
        else:
            sz, col = spec
            parts.append(f'<w:{side} w:val="single" w:sz="{sz}" w:space="0" w:color="{col}"/>')
    parts.append("</w:tcBorders>")
    tcPr.append(parse_xml("".join(parts)))


def clear_cell_shading(cell):
    """Remove any Pandoc/Word default cell shading for pure white Nature table styling."""
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:val="clear" w:color="auto" w:fill="FFFFFF"/>'))


def style_table_booktabs(table, font_pt: float = 8.0):
    """Apply classic Nature / Nature Methods three-line table (三线表) typography:
      - Thick top rule (1.5 pt = sz 12, #111827) above column headers
      - Medium-thin mid rule (0.75 pt = sz 6, #111827) below column headers
      - Thick bottom rule (1.5 pt = sz 12, #111827) below the final data row
      - ZERO vertical borders, ZERO interior row gridlines, ZERO background shading boxes.
    """
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    tblPr = table._tbl.tblPr
    for child in list(tblPr):
        if child.tag in (qn("w:tblBorders"), qn("w:tblW"), qn("w:tblLook"), qn("w:tblStyle")):
            tblPr.remove(child)
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="5000" w:type="pct"/>'))
    tblPr.append(parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        f'<w:bottom w:val="single" w:sz="12" w:space="0" w:color="111827"/>'
        f'<w:insideH w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:left w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:right w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f'<w:insideV w:val="none" w:sz="0" w:space="0" w:color="auto"/>'
        f"</w:tblBorders>"
    ))

    n_rows = len(table.rows)
    for r_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        for child in list(trPr):
            if child.tag in (qn("w:cantSplit"), qn("w:tblHeader")):
                trPr.remove(child)
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        if r_idx == 0:
            trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))

        is_header = (r_idx == 0)
        is_last = (r_idx == n_rows - 1)
        for cell in row.cells:
            clear_cell_shading(cell)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM if is_header else WD_ALIGN_VERTICAL.TOP
            if is_header:
                set_cell_margins(cell, top=80, bottom=75, left=75, right=75)
                set_cell_borders(
                    cell,
                    top=(12, "111827"),
                    bottom=(12, "111827") if is_last else (6, "111827"),
                )
            else:
                set_cell_margins(
                    cell,
                    top=70 if r_idx == 1 else 55,
                    bottom=80 if is_last else 55,
                    left=75,
                    right=75,
                )
                set_cell_borders(
                    cell,
                    top=None,
                    bottom=(12, "111827") if is_last else None,
                )
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.12
                for run in p.runs:
                    run.font.name = "Arial"
                    run.font.size = Pt(font_pt)
                    run.font.color.rgb = RGBColor(0x11, 0x18, 0x27)
                    if is_header:
                        run.font.bold = True


def make_section_landscape_for_main_tables(doc: docx.Document):
    """Switch to Landscape orientation starting at the 'Main Tables' Heading 2 so wide Tables 1 & 2
    render across 9.6 inches of printable width with zero awkward column wrapping"""
    body = doc.element.body
    target_p = None
    for p in doc.paragraphs:
        if p.text.strip() == "Main Tables":
            target_p = p
            break
    if target_p is None:
        return

    # Insert a portrait section break right before 'Main Tables' paragraph,
    # Then flip the final section (doc.sections[-1]) to Landscape
    p_before = target_p.insert_paragraph_before("")
    pPr = p_before._p.get_or_add_pPr()
    # Clone current portrait sectPr into pPr so everything before Main Tables stays Portrait
    last_sect = doc.sections[-1]
    sectPr_port = parse_xml(
        f'<w:sectPr {nsdecls("w")}>'
        f'<w:pgSz w:w="12240" w:h="15840"/>'
        f'<w:pgMar w:top="1224" w:right="1296" w:bottom="1224" w:left="1296" w:header="720" w:footer="720" w:gutter="0"/>'
        f"</w:sectPr>"
    )
    pPr.append(sectPr_port)

    # Now switch the final document section (covering Main Tables) to Landscape
    last_sect.orientation = WD_ORIENT.LANDSCAPE
    last_sect.page_width = Inches(11.0)
    last_sect.page_height = Inches(8.5)
    last_sect.left_margin = Inches(0.60)
    last_sect.right_margin = Inches(0.60)
    last_sect.top_margin = Inches(0.65)
    last_sect.bottom_margin = Inches(0.65)


def postprocess_docx(docx_path: Path, is_main: bool = True):
    """Polish tables, figure caption sizing, references formatting, and landscape Main Tables section."""
    doc = docx.Document(docx_path)

    # Style every table cleanly (use crisp 7.2 pt for wide panoramic Main Table 1 so it fits on 1 single landscape page)
    for tbl in doc.tables:
        ncols = len(tbl.columns)
        nrows = len(tbl.rows)
        fpt = 7.0 if ncols >= 10 else (7.1 if nrows >= 8 else (7.6 if ncols >= 7 else 8.2))
        style_table_booktabs(tbl, font_pt=fpt)

    # Polish figure captions & references
    in_refs = False
    for p in doc.paragraphs:
        t = p.text.strip()
        if t in ("References", "Supplementary References"):
            in_refs = True
        elif t in ("Main Figure Legends", "Main Tables", "Extended Data Figure Legends", "Extended Data Tables", "Supplementary Figure Legends", "Supplementary Tables"):
            in_refs = False

        # Center embedded figure paragraphs cleanly
        if p._p.xpath(".//w:drawing"):
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.keep_with_next = True

        # Keep figure legends crisp single-spaced so figure + legend always fit on one page
        if t.startswith("Figure ") or t.startswith("Extended Data Figure ") or t.startswith("Supplementary Figure "):
            p.paragraph_format.line_spacing = 1.09
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                if not r.font.size or r.font.size.pt >= 9.0:
                    r.font.size = Pt(8.2)

        # Tighten reference list font to Nature 8.8 pt
        if in_refs and t and t not in ("References", "Supplementary References"):
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_after = Pt(2.5)
            for r in p.runs:
                r.font.size = Pt(8.8)

        # Add clean breathing space directly below any Nature three-line table
        prev_el = p._p.getprevious()
        if prev_el is not None and prev_el.tag == qn("w:tbl") and t:
            p.paragraph_format.space_before = Pt(9)

        # Keep table titles glued cleanly right above the thick top rule (classic Nature styling)
        if t.startswith("Table 1 |") or t.startswith("Table 2 |") or t.startswith("Extended Data Table ") or t.startswith("Supplementary Table "):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            if t.startswith("Extended Data Table 2 |") or t.startswith("Supplementary Table 2 |") or t.startswith("Supplementary Table 3 |"):
                p.paragraph_format.page_break_before = True

    if is_main:
        make_section_landscape_for_main_tables(doc)
    else:
        # Also switch Supplementary / Extended Data Tables to landscape if present
        for p in doc.paragraphs:
            if p.text.strip() in ("Supplementary Tables", "Extended Data Tables"):
                p_before = p.insert_paragraph_before("")
                pPr = p_before._p.get_or_add_pPr()
                pPr.append(parse_xml(
                    f'<w:sectPr {nsdecls("w")}>'
                    f'<w:pgSz w:w="12240" w:h="15840"/>'
                    f'<w:pgMar w:top="1224" w:right="1296" w:bottom="1224" w:left="1368" w:header="720" w:footer="720" w:gutter="0"/>'
                    f"</w:sectPr>"
                ))
                last_sect = doc.sections[-1]
                last_sect.orientation = WD_ORIENT.LANDSCAPE
                last_sect.page_width = Inches(11.0)
                last_sect.page_height = Inches(8.5)
                last_sect.left_margin = Inches(0.55)
                last_sect.right_margin = Inches(0.55)
                last_sect.top_margin = Inches(0.60)
                last_sect.bottom_margin = Inches(0.60)
                break

    # Disable Word's default 220-dpi picture downsampling inside DOCX so 900-dpi PNGs stay uncompressed
    settings_el = doc.settings.element
    if settings_el.find(qn("w:doNotCompressPictures")) is None:
        settings_el.append(parse_xml(f'<w:doNotCompressPictures {nsdecls("w")}/>'))

    doc.save(docx_path)


def replace_raster_figures_with_vector_pdfs(pdf_path: Path, ordered_vec_pdfs: list[Path]):
    """Replace Word's 200-dpi downsampled raster figure bitmaps in the exported PDF
    with crisp infinite-resolution vector PDF figures at the exact same bounding box."""
    if not ordered_vec_pdfs:
        return
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    img_slots = []
    for pi, pg in enumerate(doc):
        for info in pg.get_images(full=True):
            xref = info[0]
            rects = pg.get_image_rects(xref)
            if rects:
                img_slots.append((pi, xref, rects[0]))
    if len(img_slots) != len(ordered_vec_pdfs):
        print(f"  [Vector swap skipped] {pdf_path.name}: found {len(img_slots)} image(s) vs {len(ordered_vec_pdfs)} vector PDF(s)")
        doc.close()
        return
    for (pi, xref, rect), vec_pdf in zip(img_slots, ordered_vec_pdfs):
        assert vec_pdf.exists(), f"Missing vector PDF: {vec_pdf}"
        pg = doc[pi]
        pg.delete_image(xref)
        vdoc = pymupdf.open(str(vec_pdf))
        pg.show_pdf_page(rect, vdoc, 0, keep_proportion=True)
        vdoc.close()
    tmp_out = pdf_path.with_suffix(".vec.pdf")
    doc.save(str(tmp_out), garbage=4, deflate=True)
    doc.close()
    tmp_out.replace(pdf_path)
    print(f"  [Vector PDF] Swapped {len(ordered_vec_pdfs)} figure(s) -> infinite-resolution vector PDFs ({pdf_path.stat().st_size // 1024} KB)")


def export_docx_to_pdf(docx_path: Path, pdf_path: Path):
    """Export finalized .docx to pixel-identical .pdf via Microsoft Word COM (with LibreOffice fallback)."""
    # Try Microsoft Word COM first (preserves native OMML equations & exact landscape sections)
    try:
        import win32com.client
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        try:
            tmp_pdf = pdf_path.with_suffix(".wordtmp.pdf")
            if tmp_pdf.exists():
                tmp_pdf.unlink()
            wdoc = word.Documents.Open(str(docx_path.resolve()), ReadOnly=True)
            # 17 = wdFormatPDF
            wdoc.SaveAs(str(tmp_pdf.resolve()), FileFormat=17)
            wdoc.Close(False)
            if tmp_pdf.exists() and tmp_pdf.stat().st_size > 10_000:
                tmp_pdf.replace(pdf_path)
        finally:
            word.Quit()
        if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
            print(f"  [Word COM] Exported PDF -> {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")
            return
    except Exception as exc:
        print(f"  [Word COM unavailable: {exc}] Falling back to LibreOffice...")

    # Fallback: LibreOffice headless
    soffice = r"C:\Program Files\LibreOffice\program\soffice.exe"
    subprocess.run(
        [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf_path.parent), str(docx_path)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    print(f"  [LibreOffice] Exported PDF -> {pdf_path.name} ({pdf_path.stat().st_size // 1024} KB)")


def export_one(md_path: Path, docx_path: Path, pdf_path: Path, fig_map: dict, short_header: str, is_supp: bool, double_space: bool = False, line_numbers: bool = False):
    print(f"\nExporting {md_path.name} -> {docx_path.name} & {pdf_path.name} ...")
    raw_md = md_path.read_text(encoding="utf-8")
    prep_md = preprocess_markdown(raw_md, fig_map=fig_map, is_supp=is_supp)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        prep_file = td_p / "prepared.md"
        ref_docx = td_p / "reference_nature.docx"
        prep_file.write_text(prep_md, encoding="utf-8")
        build_reference_docx(ref_docx, short_header=short_header, double_space=double_space, line_numbers=line_numbers)

        pandoc_bin = shutil.which("pandoc") or r"C:\ProgramData\anaconda3\Scripts\pandoc.exe"
        cmd = [
            pandoc_bin,
            str(prep_file),
            "--from=markdown+tex_math_dollars+pipe_tables+superscript+subscript+raw_attribute",
            "--to=docx",
            f"--reference-doc={ref_docx}",
            "--standalone",
            "-o",
            str(docx_path),
        ]
        subprocess.run(cmd, check=True)

    postprocess_docx(docx_path, is_main=(not is_supp))
    print(f"  [DOCX] Saved -> {docx_path.name} ({docx_path.stat().st_size // 1024} KB)")
    export_docx_to_pdf(docx_path, pdf_path)
    if fig_map:
        ordered_vecs = [fig_map[k].with_suffix(".pdf") for k in sorted(fig_map.keys())]
        replace_raster_figures_with_vector_pdfs(pdf_path, ordered_vecs)
    try:
        import pymupdf as fitz
        doc_p = fitz.open(pdf_path)
        blanks = []
        for pi in range(len(doc_p)):
            pg = doc_p[pi]
            # Strip running header/page number text check
            body_txt = re.sub(r"(Page \d+|Liu & Peng.*|Nature Portfolio Reporting Summary.*)", "", pg.get_text("text")).strip()
            imgs = pg.get_images()
            drawings = pg.get_drawings()
            if len(body_txt) < 15 and len(imgs) == 0 and len(drawings) < 5:
                blanks.append(pi + 1)
        print(f"  [PDF QA] {pdf_path.name}: {len(doc_p)} pages, blank pages = {blanks}")
        doc_p.close()
    except Exception as exc:
        print(f"  [PDF QA skipped: {exc}]")


def main():
    export_one(
        md_path=MS_DIR / "manuscript_main.md",
        docx_path=MS_DIR / "manuscript_main.docx",
        pdf_path=MS_DIR / "manuscript_main.pdf",
        fig_map=MAIN_FIG_MAP,
        short_header="Liu & Peng — Source fidelity of cell-state and ecosystem signatures (Main Manuscript)",
        is_supp=False,
        double_space=True,
        line_numbers=True,
    )
    export_one(
        md_path=MS_DIR / "supplementary_information.md",
        docx_path=MS_DIR / "supplementary_information.docx",
        pdf_path=MS_DIR / "supplementary_information.pdf",
        fig_map=ED_FIG_MAP,
        short_header="Liu & Peng — Source fidelity of cell-state and ecosystem signatures (Supplementary Information)",
        is_supp=True,
        double_space=False,
        line_numbers=False,
    )
    rs_md = MS_DIR / "Nature_Portfolio_Reporting_Summary.md"
    if rs_md.exists():
        export_one(
            md_path=rs_md,
            docx_path=MS_DIR / "Nature_Portfolio_Reporting_Summary.docx",
            pdf_path=MS_DIR / "Nature_Portfolio_Reporting_Summary.pdf",
            fig_map={},
            short_header="Nature Portfolio Reporting Summary — Liu & Peng (2026)",
            is_supp=True,
            double_space=False,
            line_numbers=False,
        )
    print("\nALL MANUSCRIPT, SUPPLEMENT & REPORTING SUMMARY DOCX + PDF DELIVERABLES EXPORTED SUCCESSFULLY")


if __name__ == "__main__":
    main()
