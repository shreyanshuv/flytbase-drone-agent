"""Incident report as PDF.

Renders the Markdown that report.build_report writes, so the PDF and the Markdown can never disagree.
Only the subset that report uses is handled: #, ##, ### headings, "- " bullets, **bold**, _italic_ and ---.
"""
from __future__ import annotations

import re

try:
    from fpdf import FPDF
except ImportError:          # the app still offers the Markdown report if fpdf2 is missing
    FPDF = object

SEVERITY_RGB = {"CRITICAL": (192, 38, 38), "HIGH": (217, 108, 18), "MEDIUM": (180, 140, 0),
                "LOW": (70, 130, 80), "INFO": (110, 110, 110)}
INCIDENT_HEADING = re.compile(r"^### (\d+)\. \[(\w+)\] (.*)$")
ITALIC = re.compile(r"(?<![\w_])_(?!_)(.+?)(?<!_)_(?![\w_])")
# Core PDF fonts are Latin-1 only; AI-written summaries can contain anything.
PLAIN = {"–": "-", "—": "-", "→": "->", "←": "<-", "‘": "'", "’": "'", "“": '"', "”": '"',
         "…": "...", "•": "-", "≈": "~", "⚠": "!", "✓": "ok", "✅": "ok", " ": " "}
INK, MUTED, ACCENT = (25, 25, 25), (120, 120, 120), (232, 93, 45)
BODY, LINE_H = 10, 5.2


def _latin1(text: str) -> str:
    for src, dst in PLAIN.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", "replace").decode("latin-1")


def _inline(text: str) -> str:
    """Report Markdown -> fpdf2 markup (**bold**, __italic__); neutralise markers fpdf2 would misread."""
    text = text.replace("__", "_").replace("--", "-").replace("~~", "~")
    return ITALIC.sub(r"__\1__", text)


def report_file(markdown: str, stem: str) -> tuple[bytes | str, str, str]:
    """(data, file name, mime) for a download button: PDF when fpdf2 is available, else the Markdown."""
    if FPDF is object:
        return markdown, f"{stem}.md", "text/markdown"
    return markdown_to_pdf(markdown), f"{stem}.pdf", "application/pdf"


class _ReportPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*MUTED)
        self.cell(0, 6, f"Drone Security Analyst Agent  |  page {self.page_no()}/{{nb}}", align="C")

    def keep_room(self, mm: float) -> None:
        if self.get_y() > self.h - self.b_margin - mm:
            self.add_page()

    def text_block(self, text: str, size: float = BODY, indent: float = 0, color=INK) -> None:
        self.set_font("Helvetica", "", size)
        self.set_text_color(*color)
        self.set_x(self.l_margin + indent)
        self.multi_cell(self.epw - indent, LINE_H, _inline(text), markdown=True, align="L",
                        new_x="LMARGIN", new_y="NEXT")


def _title(pdf: _ReportPDF, text: str) -> None:
    pdf.set_fill_color(*ACCENT)
    pdf.rect(pdf.l_margin, pdf.get_y(), 18, 1.4, style="F")
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 8, text, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)


def _section(pdf: _ReportPDF, text: str) -> None:
    pdf.keep_room(30)
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 7, text, new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(220, 220, 220)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(2)


def _incident(pdf: _ReportPDF, n: str, severity: str, title: str) -> None:
    pdf.keep_room(45)
    pdf.ln(3)
    rgb = SEVERITY_RGB.get(severity.upper(), SEVERITY_RGB["INFO"])
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(*rgb)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(pdf.get_string_width(severity) + 5, 6, severity, fill=True, align="C")
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*INK)
    pdf.multi_cell(0, 6, f"  {n}. {title}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(0.5)


def markdown_to_pdf(markdown: str) -> bytes:
    pdf = _ReportPDF(format="A4")
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(True, margin=18)
    pdf.set_title("Incident report")
    pdf.set_author("Drone Security Analyst Agent")
    pdf.add_page()
    for raw in markdown.splitlines():
        line = _latin1(raw.rstrip())
        if not line:
            pdf.ln(1.5)
        elif line.startswith("# "):
            _title(pdf, line[2:])
        elif line.startswith("## "):
            _section(pdf, line[3:])
        elif m := INCIDENT_HEADING.match(line):
            _incident(pdf, *m.groups())
        elif line.startswith("### "):
            _section(pdf, line[4:])
        elif line.strip() == "---":
            pdf.ln(2)
            pdf.set_draw_color(200, 200, 200)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(2)
        elif line.startswith("- "):
            pdf.set_font("Helvetica", "", BODY)
            pdf.set_text_color(*ACCENT)
            pdf.cell(5, LINE_H, "-")
            pdf.text_block(line[2:], indent=5)
        elif line.startswith("_") and line.endswith("_"):
            pdf.text_block(line, size=8.5, color=MUTED)
        else:
            pdf.text_block(line)
    return bytes(pdf.output())
