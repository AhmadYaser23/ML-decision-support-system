"""Joins cover.pdf and body.pdf into ../technical_report.pdf (run after build.js)."""
from pathlib import Path

from pypdf import PdfWriter

here = Path(__file__).parent
writer = PdfWriter()
for part in ("cover.pdf", "body.pdf"):
    writer.append(here / part)
writer.add_metadata({"/Title": "Predicting Late Deliveries at Checkout: Technical Report",
                     "/Author": "Ahmad Dweikat, Hazem Mahamdah"})
with open(here.parent / "technical_report.pdf", "wb") as f:
    writer.write(f)
for part in ("cover.pdf", "body.pdf"):
    (here / part).unlink()
print(f"Saved {here.parent / 'technical_report.pdf'} ({len(writer.pages)} pages)")
