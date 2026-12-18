"""Build the DOCX and PDF reports from the Markdown report.

Reads report/Gastric_Disease_Detection_Report.md (placeholders already
filled with real numbers from results/metrics.json by fill_report.py)
and renders it to .docx (python-docx) and .pdf (reportlab).

Usage: python report/build_report.py
"""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
MD_PATH = HERE / "Gastric_Disease_Detection_Report.md"
DOCX_PATH = HERE / "Gastric_Disease_Detection_Report.docx"
PDF_PATH = HERE / "Gastric_Disease_Detection_Report.pdf"


# ------------------------------------------------------------ markdown parse
def parse_md(text):
    """Yield ('h1'|'h2'|'h3'|'p'|'ul'|'ol'|'table'|'code'|'hr', payload)."""
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            yield ("code", "\n".join(block))
            i += 1
            continue
        if line.strip() == "---":
            yield ("hr", None)
            i += 1
            continue
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            yield (f"h{len(m.group(1))}", m.group(2).strip())
            i += 1
            continue
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            # drop the separator row (---|---)
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]
            yield ("table", rows)
            continue
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(re.sub(r"^\s*[-*]\s+", "", lines[i]))
                i += 1
            yield ("ul", items)
            continue
        if re.match(r"^\s*\d+[.)]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                items.append(re.sub(r"^\s*\d+[.)]\s+", "", lines[i]))
                i += 1
            yield ("ol", items)
            continue
        # paragraph: gather until blank line
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|", "```")) \
                and not re.match(r"^\s*[-*]\s+", lines[i]) \
                and not re.match(r"^\s*\d+[.)]\s+", lines[i]) \
                and lines[i].strip() != "---":
            para.append(lines[i].strip())
            i += 1
        yield ("p", " ".join(para))
    return


def split_inline(text):
    """Split text into (text, bold) runs on **...** markers."""
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    runs = []
    for p in parts:
        if p.startswith("**") and p.endswith("**"):
            runs.append((p[2:-2], True))
        elif p:
            runs.append((p, False))
    return runs


# ------------------------------------------------------------------- DOCX
def build_docx(blocks):
    from docx import Document
    from docx.shared import Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT

    doc = Document()
    for s in doc.sections:
        s.top_margin = Cm(1.8)
        s.bottom_margin = Cm(1.8)
        s.left_margin = Cm(2.0)
        s.right_margin = Cm(2.0)
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.line_spacing = 1.05

    def add_runs(par, text, size=None, bold_all=False, color=None):
        for txt, bold in split_inline(text):
            r = par.add_run(txt)
            r.bold = bold or bold_all
            if size:
                r.font.size = Pt(size)
            if color:
                r.font.color.rgb = RGBColor(*color)

    for kind, payload in blocks:
        if kind == "h1":
            par = doc.add_heading(level=1)
            add_runs(par, payload, size=17)
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif kind == "h2":
            par = doc.add_heading(level=2)
            add_runs(par, payload, size=13.5)
        elif kind == "h3":
            par = doc.add_heading(level=3)
            add_runs(par, payload, size=11.5)
        elif kind == "p":
            par = doc.add_paragraph()
            add_runs(par, payload)
        elif kind == "ul":
            for item in payload:
                par = doc.add_paragraph(style="List Bullet")
                add_runs(par, item)
        elif kind == "ol":
            for item in payload:
                par = doc.add_paragraph(style="List Number")
                add_runs(par, item)
        elif kind == "code":
            par = doc.add_paragraph()
            r = par.add_run(payload)
            r.font.name = "Consolas"
            r.font.size = Pt(8.5)
        elif kind == "hr":
            doc.add_paragraph("─" * 60)
        elif kind == "table":
            table = doc.add_table(rows=len(payload), cols=len(payload[0]))
            table.style = "Light Grid Accent 1"
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(payload):
                for ci, cell in enumerate(row):
                    cell_obj = table.cell(ri, ci)
                    cell_obj.text = ""
                    par = cell_obj.paragraphs[0]
                    add_runs(par, cell, size=9.5, bold_all=(ri == 0))
    doc.save(DOCX_PATH)
    print("wrote", DOCX_PATH)


# -------------------------------------------------------------------- PDF
def build_pdf(blocks):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                    Table, TableStyle, HRFlowable,
                                    Preformatted)

    def esc(t):
        return (t.replace("&", "&amp;").replace("<", "&lt;")
                 .replace(">", "&gt;"))

    def inline(t):
        t = esc(t)
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
        return t

    styles = {
        "h1": ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=16,
                             leading=20, alignment=1, spaceAfter=6),
        "h2": ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12.5,
                             leading=15, spaceBefore=10, spaceAfter=4),
        "h3": ParagraphStyle("h3", fontName="Helvetica-Bold", fontSize=11,
                             leading=13, spaceBefore=8, spaceAfter=3),
        "p": ParagraphStyle("p", fontName="Helvetica", fontSize=10,
                            leading=13.5, spaceAfter=4),
        "li": ParagraphStyle("li", fontName="Helvetica", fontSize=10,
                             leading=13.5, spaceAfter=2, leftIndent=14,
                             bulletIndent=4),
        "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=8.5,
                               leading=11),
        "cellh": ParagraphStyle("cellh", fontName="Helvetica-Bold",
                                fontSize=8.5, leading=11),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=7.5,
                               leading=10),
    }

    story = []
    for kind, payload in blocks:
        if kind == "h1":
            story.append(Paragraph(inline(payload), styles["h1"]))
        elif kind == "h2":
            story.append(Paragraph(inline(payload), styles["h2"]))
        elif kind == "h3":
            story.append(Paragraph(inline(payload), styles["h3"]))
        elif kind == "p":
            story.append(Paragraph(inline(payload), styles["p"]))
        elif kind == "ul":
            for item in payload:
                story.append(Paragraph(inline(item), styles["li"],
                                       bulletText="•"))
        elif kind == "ol":
            for n, item in enumerate(payload, 1):
                story.append(Paragraph(inline(item), styles["li"],
                                       bulletText=f"{n}."))
        elif kind == "code":
            story.append(Preformatted(esc(payload), styles["code"]))
            story.append(Spacer(1, 4))
        elif kind == "hr":
            story.append(HRFlowable(width="100%", thickness=0.7,
                                    color=colors.HexColor("#2e6f9e")))
            story.append(Spacer(1, 6))
        elif kind == "table":
            data = []
            for ri, row in enumerate(payload):
                st = styles["cellh"] if ri == 0 else styles["cell"]
                data.append([Paragraph(inline(c), st) for c in row])
            widths = [None] * len(payload[0])
            t = Table(data, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2e6f9e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db8c9")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]))
            story.append(t)
            story.append(Spacer(1, 6))

    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                            leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                            title="Gastric Disease Detection from Endoscopy Images",
                            author="Machine Learning Course Assignment")
    doc.build(story)
    print("wrote", PDF_PATH)


def main():
    text = MD_PATH.read_text()
    blocks = list(parse_md(text))
    build_docx(blocks)
    build_pdf(blocks)


if __name__ == "__main__":
    main()
