"""Export presentation/index.html to a PDF and a PowerPoint file.

- presentation/vehicle-type-recognition-slides.pdf: headless Chrome print, one 1920x1080 page per slide
- presentation/vehicle-type-recognition-slides.pptx: one full-slide picture per slide (Chrome screenshot,
  final animation state) with the slide's speaker notes and its heading as the picture's alt text

Usage: python src/export_slides.py      (needs Google Chrome and python-pptx; fonts load from Google Fonts)
"""
import html
import re
import subprocess
import tempfile
from pathlib import Path

from pptx import Presentation
from pptx.util import Emu, Inches

REPO = Path(__file__).resolve().parent.parent
DECK = REPO / "presentation" / "index.html"
OUT = REPO / "presentation" / "vehicle-type-recognition-slides"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

src = DECK.read_text(encoding="utf-8")
sections = re.findall(r'<section class="slide[^"]*"[^>]*>(.*?)</section>', src, flags=re.S)


def plain(s):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s))).strip()


notes = [plain(m.group(1)) if (m := re.search(r'<aside class="notes">(.*?)</aside>', s, re.S)) else "" for s in sections]
heads = [plain(m.group(1)) if (m := re.search(r"<h[12][^>]*>(.*?)</h[12]>", s, re.S)) else f"Slide {i + 1}" for i, s in enumerate(sections)]

tmp = Path(tempfile.mkdtemp(prefix="slides_"))
common = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / 'profile'}", "--virtual-time-budget=8000"]

subprocess.run(common + ["--no-pdf-header-footer", f"--print-to-pdf={OUT}.pdf", DECK.as_uri()], check=True, capture_output=True)

shots = []
for i in range(len(sections)):
    png = tmp / f"slide-{i + 1:02d}.png"
    subprocess.run(common + ["--window-size=1920,1080", f"--screenshot={png}", f"{DECK.as_uri()}#{i + 1}"], check=True, capture_output=True)
    shots.append(png)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]
for png, head, note in zip(shots, heads, notes):
    slide = prs.slides.add_slide(blank)
    pic = slide.shapes.add_picture(str(png), 0, 0, width=prs.slide_width, height=prs.slide_height)
    pic.name = head[:60]
    pic._element.nvPicPr.cNvPr.set("descr", head)
    slide.notes_slide.notes_text_frame.text = note
prs.core_properties.title = "Vehicle Type Recognition for NJIT Parking Entrances"
prs.core_properties.author = "Dorukhan Cakir"
prs.save(f"{OUT}.pptx")
print(f"{len(shots)} slides -> {OUT}.pptx and {OUT}.pdf")
print("screenshots in", tmp)
