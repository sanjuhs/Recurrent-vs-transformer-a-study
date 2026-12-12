"""Create the vector timing diagram for the manuscript and repository."""

from pathlib import Path

from reportlab import __file__ as reportlab_file
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

fonts = Path(reportlab_file).parent / "fonts"
pdfmetrics.registerFont(TTFont("Vera", str(fonts / "Vera.ttf")))
pdfmetrics.registerFont(TTFont("VeraBold", str(fonts / "VeraBd.ttf")))
OUT = Path("build")
OUT.mkdir(exist_ok=True)
pdf = Canvas(str(OUT / "timing.pdf"), pagesize=(520, 146), invariant=1)
pdf.setTitle("How a delayed clue changes the four stored bits")
ink = "#172F41"
teal = "#006E67"
gray = "#526878"
pale = "#DBE6EA"
gold = "#AA511F"


def text(x, y, string, color=ink, size=10, bold=False):
    pdf.setFont("VeraBold" if bold else "Vera", size)
    pdf.setFillColor(HexColor(color))
    pdf.drawCentredString(x, y, string)


def bits(x, row, entries):
    for j, (value, color) in enumerate(entries):
        offset = x + (j - (len(entries)-1)/2) * 28
        pdf.setFillColor(HexColor(color))
        pdf.roundRect(offset-12.5, row-9, 25, 20, 3, stroke=0, fill=1)
        text(offset, row-2, value, ink if color == pale else "#FFFFFF", 11, True)


pdf.setFillColor(HexColor("#F3F7F8"))
pdf.roundRect(0, 0, 520, 146, 7, stroke=0, fill=1)
for x in (172, 348):
    pdf.setStrokeColor(HexColor("#BBCDD2"))
    pdf.line(x, 15, x, 131)
for x, title, example, sub, detail in [
    (86, "1   Read four codes", "A 10    B 00    C 11    D 01", "Save the first bits", "4 of 4 bits used"),
    (260, "2   Reveal the pair", "Keep A and C", "Drop B and D", "2 of 4 bits used"),
    (434, "3   Read the new code", "Y  01", "Save both bits of Y", "4 of 4 bits used"),
]:
    text(x, 122, title, ink, 10.8, True)
    text(x, 101, example, gray, 9.5)
    text(x, 36, sub, ink, 10, True)
    text(x, 19, detail, gray, 9)
bits(86, 68, [("1", teal), ("0", teal), ("1", teal), ("0", teal)])
bits(260, 68, [("1", teal), ("1", teal), ("", pale), ("", pale)])
bits(434, 68, [("1", teal), ("1", teal), ("0", gold), ("1", gold)])
pdf.save()
