"""Build presentation/vehicle-type-recognition-slides.pptx as native, editable PowerPoint slides with animations.

1. Headless Chrome lays out presentation/index.html with the fonts switched to Bahnschrift (ships with Windows,
   so the .pptx needs no font install) and dumps every element's box, style and entrance animation.
2. python-pptx rebuilds each slide from shapes, text boxes and pictures at the same positions.
3. PowerPoint (COM) adds the entrance animations (same order and delays as the HTML deck, all automatic on
   slide arrival) and fade transitions, saves the deck and renders each slide to PNG for checking.

Usage: python src/export_pptx.py   (Windows with Google Chrome, PowerPoint, python-pptx and pywin32)
"""
import base64
import html
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import win32com.client
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

REPO = Path(__file__).resolve().parent.parent
PRES = REPO / "presentation"
DECK = PRES / "index.html"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else PRES / "vehicle-type-recognition-slides.pptx"
CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
TMP = Path(tempfile.mkdtemp(prefix="pptx_"))
PNG = Path(sys.argv[1]) if len(sys.argv) > 1 else TMP / "png"
E = 6350  # EMU per CSS px: the 1920-px stage maps onto a 13.333-inch slide

# ---------------------------------------------------------------- 1. layout dump in headless Chrome
DUMP_JS = r"""
(function () {
function run() {
  const stage = document.getElementById('stage'); stage.style.transform = 'none';
  const kill = document.createElement('style');
  kill.textContent = '*,*::before,*::after{animation:none!important;transition:none!important}';
  const px = v => parseFloat(v) || 0;
  const painted = c => c && c !== 'transparent' && !/rgba\(\s*0,\s*0,\s*0,\s*0\s*\)/.test(c);
  // Barlow -> Bahnschrift. The font file is loaded as a web font ('BV') and its width and weight axes are set
  // directly, because Chrome does not apply the width axis to the installed copy. No kerning, like PowerPoint.
  const all = [...document.querySelectorAll('.slide, .slide *')];
  const orig = all.map(el => { const cs = getComputedStyle(el); return [cs.fontFamily, parseInt(cs.fontWeight)]; });
  all.forEach((el, i) => {
    const [fam, wt] = orig[i]; const cond = /Barlow Condensed/i.test(fam);
    const nw = cond ? (wt >= 800 ? 700 : wt >= 600 ? 600 : 400) : (wt >= 600 ? 600 : 400);
    const set = (k, v) => el.style.setProperty(k, v, 'important');
    set('font-family', 'BV'); set('font-stretch', cond ? '75%' : '100%'); set('font-weight', String(nw));
    set('font-variation-settings', `'wdth' ${cond ? 75 : 100}, 'wght' ${nw}`); set('font-kerning', 'none'); set('font-synthesis', 'none');
    el.dataset.cond = cond ? '1' : '0';
  });
  // ascent of the font as a fraction of the font size: baseline = top of a text range + ASC * font size
  const probe = document.createElement('div');
  probe.style.cssText = "position:absolute;left:0;top:0;font-family:BV;font-size:100px;line-height:normal;white-space:nowrap;font-kerning:none";
  probe.innerHTML = '<span>H</span><span style="display:inline-block;width:0;height:0;vertical-align:baseline"></span>';
  stage.appendChild(probe);
  const ASC = (probe.lastChild.getBoundingClientRect().bottom - probe.firstChild.getBoundingClientRect().top) / 100;
  probe.remove();
  const S = [...document.querySelectorAll('.slide')]; const out = [];
  S.forEach((s, si) => {
    if (kill.parentNode) kill.remove();
    show(si);
    const anim = new Map(), pb = new Map(), pa = new Map();
    s.querySelectorAll('*').forEach(el => {
      const cs = getComputedStyle(el);
      if (cs.animationName && cs.animationName !== 'none') anim.set(el, { n: cs.animationName.split(',')[0].trim(), d: px(cs.animationDelay), t: px(cs.animationDuration) });
      for (const [p, m] of [['::before', pb], ['::after', pa]]) { const ps = getComputedStyle(el, p); if (ps.content !== 'none' && ps.animationName && ps.animationName !== 'none') m.set(el, { n: ps.animationName.split(',')[0].trim(), d: px(ps.animationDelay), t: px(ps.animationDuration) }); }
    });
    document.head.appendChild(kill); void s.offsetHeight;
    const sr = stage.getBoundingClientRect(); const items = [];
    const R = r => ({ x: r.left - sr.left, y: r.top - sr.top, w: r.width, h: r.height });
    const animOf = el => { for (let e = el; e && e !== s.parentElement; e = e.parentElement) if (anim.has(e)) return anim.get(e); return null; };
    const opOf = el => { let o = 1; for (let e = el; e && e !== s; e = e.parentElement) o *= parseFloat(getComputedStyle(e).opacity); return o; };
    const isInline = el => { const d = getComputedStyle(el).display; return d === 'inline' || d === 'contents' || el.tagName === 'BR'; };
    const textBlock = el => /\S/.test(el.textContent) && [...el.querySelectorAll('*')].every(isInline);
    const style = el => { const cs = getComputedStyle(el); return { c: cs.color, w: cs.fontWeight, cond: el.dataset.cond, fs: px(cs.fontSize), tt: cs.textTransform, ls: cs.letterSpacing }; };
    // inline elements with side margins or padding get an en space so the gap survives
    const runs = (el, acc) => {
      for (const n of el.childNodes) {
        if (n.nodeType === 3) acc.push({ s: n.textContent, ...style(n.parentElement) });
        else if (n.nodeType === 1) {
          if (n.tagName === 'BR') { acc.push({ br: 1 }); continue; }
          const c = getComputedStyle(n), gl = px(c.marginLeft) + px(c.paddingLeft), gr = px(c.marginRight) + px(c.paddingRight);
          if (gl > 2) acc.push({ s: ' ', ...style(n) });
          runs(n, acc);
          if (gr > 2) acc.push({ s: ' ', ...style(n) });
        }
      }
      return acc;
    };
    const baselineOf = el => {
      const m = document.createElement('span'); m.style.cssText = 'display:inline-block;width:0;height:0;vertical-align:baseline';
      el.insertBefore(m, el.firstChild); const b = m.getBoundingClientRect().bottom - sr.top; m.remove(); return b;
    };
    function walk(el) {
      const cs = getComputedStyle(el);
      if (cs.display === 'none' || el.tagName === 'ASIDE' || el.tagName === 'SCRIPT') return;
      const r = el.getBoundingClientRect(); const a = animOf(el);
      if (el.tagName === 'IMG') { items.push({ t: 'img', src: el.getAttribute('src'), alt: el.alt, ...R(r), a }); return; }
      if (el.tagName.toLowerCase() === 'svg') { items.push({ t: 'svg', html: el.outerHTML, label: el.getAttribute('aria-label') || '', ...R(r), a }); return; }
      const sides = ['Top', 'Right', 'Bottom', 'Left'];
      const bw = sides.map(k => px(cs['border' + k + 'Width'])), bc = sides.map(k => cs['border' + k + 'Color']), bs = sides.map(k => cs['border' + k + 'Style']);
      const bgi = cs.backgroundImage !== 'none' ? cs.backgroundImage : null;
      if (painted(cs.backgroundColor) || bgi || bw.some((w, j) => w > 0 && bs[j] !== 'none'))
        items.push({ t: 'box', ...R(r), bg: cs.backgroundColor, bgi, bw, bc, bs, rad: cs.borderTopLeftRadius, op: opOf(el), a });
      for (const [p, m] of [['::before', pb], ['::after', pa]]) {
        const ps = getComputedStyle(el, p);
        if (ps.content !== 'none' && ps.position === 'absolute' && painted(ps.backgroundColor)) {
          const w = px(ps.width); const x = ps.left !== 'auto' ? r.left + px(ps.left) : r.right - px(ps.right) - w;
          const top = px(ps.top), bot = px(ps.bottom);
          items.push({ t: 'box', x: x - sr.left, y: r.top + top - sr.top, w, h: r.height - top - bot, bg: ps.backgroundColor, bgi: null, bw: [0, 0, 0, 0], bc: [], bs: [], rad: '0px', op: opOf(el), a: m.get(el) || a });
        }
      }
      if (textBlock(el)) {
        const rng = document.createRange(); rng.selectNodeContents(el);
        const lh = cs.lineHeight === 'normal' ? px(cs.fontSize) * 1.2 : px(cs.lineHeight);
        const q = rng.getBoundingClientRect(), lines = Math.max(1, Math.round(q.height / lh));
        if (/flex|grid/.test(cs.display))   // text centred by flexbox: take the text's own box
          items.push({ t: 'text', ...R(q), pad: [0, 0, 0, 0], ta: 'left', lh, bl: q.top - sr.top + ASC * px(cs.fontSize), lines, runs: runs(el, []), a, op: opOf(el) });
        else
          items.push({ t: 'text', ...R(r), pad: [px(cs.paddingTop) + bw[0], px(cs.paddingRight) + bw[1], px(cs.paddingBottom) + bw[2], px(cs.paddingLeft) + bw[3]], ta: cs.textAlign, lh, bl: baselineOf(el), lines, runs: runs(el, []), a, op: opOf(el) });
        return;
      }
      for (const n of el.childNodes) {
        if (n.nodeType === 3 && /\S/.test(n.textContent)) {   // bare text in a flex container
          const rng = document.createRange(); rng.selectNodeContents(n); const q = rng.getBoundingClientRect();
          items.push({ t: 'text', ...R(q), pad: [0, 0, 0, 0], ta: 'left', lh: q.height, bl: q.top - sr.top + ASC * px(cs.fontSize), lines: 1, runs: [{ s: n.textContent, ...style(el) }], a, op: opOf(el) });
        } else if (n.nodeType === 1) walk(n);
      }
    }
    for (const c of s.children) walk(c);
    const nt = s.querySelector('aside.notes');
    out.push({ items, notes: nt ? nt.textContent.trim().replace(/\s+/g, ' ') : '' });
  });
  const pre = document.createElement('pre'); pre.id = 'dump'; pre.textContent = JSON.stringify(out);
  document.body.innerHTML = ''; document.body.appendChild(pre);
}
window.addEventListener('load', () => document.fonts.load('20px BV').then(() => document.fonts.ready).then(() => setTimeout(run, 50)));
})();
"""
FONT = Path(r"C:\Windows\Fonts\bahnschrift.ttf")
FONT_FACE = ("<style>@font-face{font-family:'BV';src:url(data:font/ttf;base64,%s) format('truetype');"
             "font-weight:300 700;font-stretch:75%% 100%%}</style>" % base64.b64encode(FONT.read_bytes()).decode())


def chrome(*args, out=False):
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--user-data-dir={TMP / 'profile'}", "--virtual-time-budget=10000", *args]
    return subprocess.run(cmd, check=True, capture_output=True, text=out, encoding="utf-8" if out else None).stdout


src = DECK.read_text(encoding="utf-8")
src = src.replace("</head>", FONT_FACE + "</head>", 1).replace("</body>", f"<script>{DUMP_JS}</script>\n</body>", 1)
dump_page = PRES / "_export_dump.html"  # next to index.html so image paths and the #hash work
dump_page.write_text(src, encoding="utf-8")
try:
    dom = chrome("--window-size=1920,1080", "--dump-dom", dump_page.as_uri(), out=True)
finally:
    dump_page.unlink()
slides = json.loads(html.unescape(re.search(r'<pre id="dump">(.*?)</pre>', dom, re.S).group(1)))
print(f"dumped {len(slides)} slides, {sum(len(s['items']) for s in slides)} elements")

# ---------------------------------------------------------------- generated pictures
def background(path):
    """The slides' radial gradient: #2A2B2E at (72%, 28%) fading to #1C1D1F at 62%."""
    w, h, s = 480, 270, 4
    c0, c1 = (0x2A, 0x2B, 0x2E), (0x1C, 0x1D, 0x1F)
    cx, cy = 0.72 * w, 0.28 * h
    rx, ry = math.sqrt(2) * max(cx, w - cx), math.sqrt(2) * max(cy, h - cy)
    im = Image.new("RGB", (w, h))
    px_ = im.load()
    for y in range(h):
        for x in range(w):
            t = min(1.0, math.hypot((x - cx) / rx, (y - cy) / ry) / 0.62)
            px_[x, y] = tuple(round(a + (b - a) * t) for a, b in zip(c0, c1))
    im.resize((w * s, h * s), Image.BICUBIC).save(path)


def hazard(path, w, h):
    """repeating-linear-gradient(-45deg, #FFC820 0 26px, #141414 26px 52px), drawn at 2x."""
    W, H = int(w * 2), int(h * 2)
    im = Image.new("RGB", (W, H))
    p = im.load()
    for y in range(H):
        for x in range(W):
            p[x, y] = (0xFF, 0xC8, 0x20) if ((x + y) / 2 * 0.70711) % 52 < 26 else (0x14, 0x14, 0x14)
    im.save(path)


# ---------------------------------------------------------------- 2. build the slides
def col(c):
    m = re.match(r"rgba?\(([^)]+)\)", c or "")
    if not m:
        return None, 0.0
    v = [float(x) for x in re.split(r"[,\s/]+", m.group(1).strip()) if x]
    return "%02X%02X%02X" % tuple(int(round(x)) for x in v[:3]), (v[3] if len(v) > 3 else 1.0)


def emu(v):
    return Emu(int(round(v * E)))


def alpha(fill_parent, a):
    if a < 0.999:
        clr = fill_parent.find(".//" + qn("a:srgbClr"))
        etree.SubElement(clr, qn("a:alpha")).set("val", str(int(a * 100000)))


EFFECT = {"up": "fade", "fade": "fade", "grow": "wipeL", "paint": "wipeB", "pop": "zoom", "drop": "flyT"}


def name_for(a, label):
    label = re.sub(r"[|\s]+", " ", label).strip()[:48] or "shape"
    return f"anim|{EFFECT.get(a['n'], 'fade')}|{a['d']:.2f}|{a['t']:.2f}|{label}" if a else label


def rect(slide, x, y, w, h, fill=None, a=1.0, line=None, lw=0.0, dash=False, radius=0.0, oval=False, name="box"):
    kind = MSO_SHAPE.OVAL if oval else MSO_SHAPE.ROUNDED_RECTANGLE if radius > 0 else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(kind, emu(x), emu(y), emu(max(w, 0.5)), emu(max(h, 0.5)))
    if radius > 0 and not oval:
        sh.adjustments[0] = min(0.5, radius / max(1e-6, min(w, h)))
    if fill and a > 0.001:
        sh.fill.solid()
        sh.fill.fore_color.rgb = RGBColor.from_string(fill)
        alpha(sh._element.spPr.find(qn("a:solidFill")), a)
    else:
        sh.fill.background()
    if line and lw > 0:
        sh.line.color.rgb = RGBColor.from_string(line)
        sh.line.width = emu(lw)
        if dash:
            sh.line.dash_style = MSO_LINE.DASH
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    sh.name = name
    return sh


def do_box(slide, it, k):
    x, y, w, h = it["x"], it["y"], it["w"], it["h"]
    nm = name_for(it["a"], "box")
    if it.get("bgi") and "repeating-linear-gradient" in it["bgi"]:
        f = TMP / f"hazard_{k}.png"
        hazard(f, w, h)
        slide.shapes.add_picture(str(f), emu(x), emu(y), emu(w), emu(h)).name = name_for(it["a"], "hazard stripe")
        return
    bg, ba = col(it["bg"])
    ba *= it["op"]
    rad = it["rad"]
    oval = rad.endswith("%") and float(rad[:-1]) >= 50
    r = 0.0 if rad.endswith("%") else float(re.match(r"[\d.]+", rad).group(0))
    bc = [col(c) for c in it["bc"]]
    sides = [i for i in range(4) if it["bw"][i] > 0 and it["bs"][i] not in ("none", "hidden")]
    uniform = len(sides) == 4 and len({it["bw"][i] for i in sides}) == 1 and len({bc[i][0] for i in sides}) == 1
    if uniform:
        lw = it["bw"][0]
        rect(slide, x + lw / 2, y + lw / 2, w - lw, h - lw, fill=bg, a=ba, line=bc[0][0], lw=lw, dash=it["bs"][0] == "dashed", radius=max(0, r - lw / 2), oval=oval, name=nm)
        return
    if bg and ba > 0.001:
        rect(slide, x, y, w, h, fill=bg, a=ba, radius=r, oval=oval, name=nm)
    for i in sides:
        b = it["bw"][i]
        geo = [(x, y, w, b), (x + w - b, y, b, h), (x, y + h - b, w, b), (x, y, b, h)][i]
        rect(slide, *geo, fill=bc[i][0], a=bc[i][1] * it["op"], name=nm)


def font_of(run):
    cond, wt = run["cond"] == "1", int(float(run["w"]))
    if cond:
        return ("Bahnschrift Condensed", True) if wt >= 700 else ("Bahnschrift SemiBold Condensed", False) if wt >= 600 else ("Bahnschrift Condensed", False)
    return ("Bahnschrift", True) if wt >= 700 else ("Bahnschrift SemiBold", False) if wt >= 600 else ("Bahnschrift", False)


def segments(runs):
    """CSS white-space:normal: collapse spaces, trim at line starts and ends; apply text-transform."""
    segs = []
    for r in runs:
        if r.get("br"):
            segs.append(None)
            continue
        t = re.sub(r"[ \t\r\n\f]+", " ", r["s"])  # collapse like CSS; the en spaces added for gaps stay
        if r["tt"] == "uppercase":
            t = t.upper()
        prev_space = not segs or segs[-1] is None or segs[-1][0].endswith(" ")
        if prev_space:
            t = t.lstrip(" ")
        if t:
            segs.append((t, r))
    out = []
    for i, s in enumerate(segs):
        if s is not None and (i + 1 == len(segs) or segs[i + 1] is None):
            s = (s[0].rstrip(" "), s[1])
        out.append(s)
    return [s for s in out if s is None or s[0]]


ALIGN = {"right": PP_ALIGN.RIGHT, "end": PP_ALIGN.RIGHT, "center": PP_ALIGN.CENTER}


def do_text(slide, it):
    pt_, pr, pb, pl = it["pad"]
    x, y, w, h = it["x"] + pl, it["y"] + pt_, it["w"] - pl - pr, it["h"] - pt_ - pb
    # PowerPoint puts the first baseline 0.75 x the (exact) line spacing below the box top; CSS centres the
    # line instead, so place the box from Chrome's measured baseline
    y = it["bl"] - 0.75 * it["lh"]
    wrap = it["lines"] > 1
    if wrap:  # a little slack so PowerPoint's metrics don't add a line
        slack = w * 0.03
        x -= slack if it["ta"] in ("right", "end") else slack / 2 if it["ta"] == "center" else 0
        w += slack
    segs = segments(it["runs"])
    text = "".join(s[0] if s else "\n" for s in segs)
    tb = slide.shapes.add_textbox(emu(x), emu(y), emu(max(w, 1)), emu(max(h, 1)))
    tb.name = name_for(it["a"], text)
    tf = tb.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.word_wrap = wrap
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = ALIGN.get(it["ta"], PP_ALIGN.LEFT)
    p.line_spacing = Pt(it["lh"] * 0.5)
    for s in segs:
        if s is None:
            p.add_line_break()
            continue
        t, r = s
        run = p.add_run()
        run.text = t
        f = run.font
        f.name, f.bold = font_of(r)
        f.size = Pt(r["fs"] * 0.5)
        hexc, a = col(r["c"])
        f.color.rgb = RGBColor.from_string(hexc)
        rpr = run._r.get_or_add_rPr()
        if a * it["op"] < 0.999:
            alpha(rpr, a * it["op"])
        if r["ls"] not in ("normal", "0px"):
            rpr.set("spc", str(int(round(float(r["ls"].rstrip("px")) * 50))))


def do_svg(slide, it, k):
    f_html, f_png = TMP / f"svg_{k}.html", TMP / f"svg_{k}.png"
    f_html.write_text(f'<!DOCTYPE html><html><body style="margin:0;background:transparent">{it["html"]}</body></html>', encoding="utf-8")
    chrome(f"--window-size={math.ceil(it['w'])},{math.ceil(it['h'])}", "--force-device-scale-factor=2", "--default-background-color=00000000", f"--screenshot={f_png}", f_html.as_uri())
    pic = slide.shapes.add_picture(str(f_png), emu(it["x"]), emu(it["y"]), emu(it["w"]), emu(it["h"]))
    pic.name = name_for(it["a"], "diagram")
    pic._element.nvPicPr.cNvPr.set("descr", it["label"])


prs = Presentation()
prs.slide_width, prs.slide_height = Emu(1920 * E), Emu(1080 * E)
bgfile = TMP / "background.png"
background(bgfile)
master = prs.slide_master
_, rid = master.part.get_or_add_image_part(str(bgfile))
cSld = master._element.find(qn("p:cSld"))
for old in cSld.findall(qn("p:bg")):
    cSld.remove(old)
cSld.insert(0, etree.fromstring(
    f'<p:bg xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    f'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><p:bgPr><a:blipFill dpi="0" rotWithShape="1"><a:blip r:embed="{rid}"/>'
    f'<a:srcRect/><a:stretch><a:fillRect/></a:stretch></a:blipFill><a:effectLst/></p:bgPr></p:bg>'))

k = 0
for sd in slides:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    for it in sd["items"]:
        k += 1
        if it["t"] == "box":
            do_box(slide, it, k)
        elif it["t"] == "text":
            do_text(slide, it)
        elif it["t"] == "img":
            pic = slide.shapes.add_picture(str(PRES / it["src"]), emu(it["x"]), emu(it["y"]), emu(it["w"]), emu(it["h"]))
            pic.name = name_for(it["a"], it["alt"] or "picture")
            pic._element.nvPicPr.cNvPr.set("descr", it["alt"])
        elif it["t"] == "svg":
            do_svg(slide, it, k)
    slide.notes_slide.notes_text_frame.text = sd["notes"]
prs.core_properties.title = "Vehicle Type Recognition for NJIT Parking Entrances"
prs.core_properties.author = "Dorukhan Cakir"
raw = TMP / "raw.pptx"
prs.save(raw)

# ---------------------------------------------------------------- 3. animations and transitions in PowerPoint
EFFECT_ID = {"fade": 10, "wipeL": 22, "wipeB": 22, "zoom": 53, "flyT": 2}
DIRECTION = {"wipeL": 4, "wipeB": 3, "flyT": 1}  # msoAnimDirectionLeft / Down / Up
app = win32com.client.Dispatch("PowerPoint.Application")
pres = app.Presentations.Open(str(raw), 0, 0, 0)
counts = []
for si in range(1, pres.Slides.Count + 1):
    s = pres.Slides.Item(si)
    s.SlideShowTransition.EntryEffect = 3849  # ppEffectFadeSmoothly
    s.SlideShowTransition.Duration = 0.5
    todo = []
    for i in range(1, s.Shapes.Count + 1):
        sh = s.Shapes.Item(i)
        if sh.Name.startswith("anim|"):
            _, eff, d, t, label = sh.Name.split("|", 4)
            todo.append((float(d), i, sh, eff, float(t), label))
    for d, _, sh, eff, t, label in sorted(todo, key=lambda z: (z[0], z[1])):
        try:
            e = s.TimeLine.MainSequence.AddEffect(sh, EFFECT_ID[eff], 0, 2)  # msoAnimTriggerWithPrevious
        except Exception:
            e = s.TimeLine.MainSequence.AddEffect(sh, 10, 0, 2)
        if eff in DIRECTION:
            try:
                e.EffectParameters.Direction = DIRECTION[eff]
            except Exception:
                pass
        e.Timing.Duration = max(0.3, t)
        e.Timing.TriggerDelayTime = d
        sh.Name = label
    counts.append(s.TimeLine.MainSequence.Count)
pres.SaveAs(str(OUT), 24)  # ppSaveAsOpenXMLPresentation
PNG.mkdir(parents=True, exist_ok=True)
for si in range(1, pres.Slides.Count + 1):
    pres.Slides.Item(si).Export(str(PNG / f"slide-{si:02d}.png"), "PNG", 1920, 1080)
pres.Close()
if app.Presentations.Count == 0:
    app.Quit()
print("animations per slide:", counts)
print("saved", OUT)
print("png", PNG)
