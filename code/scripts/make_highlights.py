import os
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

ROOT = r"C:\Users\Administrator\Documents\Trae-CN\temp_20261206_19\submission"
doc = Document()
style = doc.styles["Normal"]
style.font.name = "Times New Roman"
style.font.size = Pt(11)

h = doc.add_paragraph()
r = h.add_run("Highlights")
r.bold = True
r.font.size = Pt(12)

bullets = [
    "A physics-grounded night-driving benchmark with paired noise-free references.",
    "A clipping-constrained local exposure field derived from sensor-noise calibration.",
    "A learned policy selects the operating point from image statistics, not pixels.",
    "Enhancement helps at 0.3 lx but harms well-exposed frames; a gate resolves this.",
    "PAX improves AP75 by 14.2% at 0.3 lx and lowers calibration error by 9.9%.",
]
for b in bullets:
    p = doc.add_paragraph(b, style="List Bullet")
    p.paragraph_format.space_after = Pt(2)

doc.save(os.path.join(ROOT, "author", "highlights.docx"))
print("saved", [len(b) for b in bullets])
