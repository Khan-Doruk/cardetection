"""Export presentation/index.html to presentation/vehicle-type-recognition-slides.pdf (static, one 1920x1080 page
per slide, final animation state). The animated PowerPoint is built by src/export_pptx.py.

Usage: python src/export_slides.py      (needs Google Chrome; fonts load from Google Fonts)
"""
import subprocess
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DECK = REPO / "presentation" / "index.html"
OUT = REPO / "presentation" / "vehicle-type-recognition-slides.pdf"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"

tmp = Path(tempfile.mkdtemp(prefix="slides_"))
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={tmp / 'profile'}",
                "--virtual-time-budget=8000", "--no-pdf-header-footer", f"--print-to-pdf={OUT}", DECK.as_uri()],
               check=True, capture_output=True)
print("saved", OUT)
