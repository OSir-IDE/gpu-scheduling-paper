"""Typesets the compact paper (doc tab "Paper (15 pages)", exported as paper/paper_15p.md) in a conference style
modelled on the EurOMA / Emerald format: A4, Times New Roman, justified, structured abstract, Harvard-style
references. Register IDs such as [E2.2] are removed (they stay in the doc for checking). Figures come from risultati/.
Run from the project folder: python paper/build_paper.py [font_pt] ["Author One, Author Two, ..."]  -> paper/paper_15p.html, then print with Edge."""
import re, sys, os, base64, markdown
PT = float(sys.argv[1]) if len(sys.argv) > 1 else 11
AUTHORS = sys.argv[2] if len(sys.argv) > 2 else "Group 7"   # course version: pass the names; conference version: keep anonymous
FIG = {1: "fig5_autoscale_24h.png", 2: "fig16_calibrated_fleet.png", 3: "fig15_many_models.png",
       4: "fig18_deferral_pooling.png", 5: "fig20_framework.png", 6: "fig19_reserve_rent.png"}
WIDE = {1, 3, 4, 5}   # figures with small text or two panels are printed at full width
md = open("paper/paper_15p.md", encoding="utf8").read()
md = re.sub(r"^Compact version for submission.*\n", "", md, flags=re.M)
if AUTHORS == "Group 7":   # anonymous version: the repository URL names an author
    md = md.replace("https://github.com/OSir-IDE/gpu-scheduling-paper", "[repository link withheld for anonymous review]")
md = md.replace("&#91;", "[").replace("\\[", "[").replace("\\]", "]")
md = re.sub(r"\s*\[(?:[A-Z]\.\d(?:[–\-][A-Z]?\.?\d)?|E\d\.\d|[A-Z]\.\d)(?:,\s*(?:[A-Z]\d?\.\d(?:[–\-][A-Z]?\.?\d)?))*\]", "", md)
_seen = [0]
def img(m):
    # images are numbered by order of appearance: the alt text in the doc can lag behind a renumbering
    _seen[0] += 1; n = _seen[0]; b = base64.b64encode(open(f"risultati/{FIG[n]}", "rb").read()).decode()
    wide = " wide" if n in WIDE else ""
    return f'<img class="fig{wide}" src="data:image/png;base64,{b}" alt="Figure {n}">'
md = re.sub(r"\[image: [^\]]*\]", img, md)
assert _seen[0] == len(FIG), f"{_seen[0]} images in the text, {len(FIG)} figure files"
for n in FIG:  # each caption must follow its own image
    assert f"**Figure {n}.**" in md, f"caption of Figure {n} missing"
title, body = md.split("\n", 1)
html = markdown.markdown(body, extensions=["tables"])
# abstract block: everything between "Abstract" heading and section 1
html = re.sub(r"(<h2>Abstract</h2>)(.*?)(?=<h2>1 )", lambda m: f'<div class="abstract">{m.group(1)}{m.group(2)}</div>', html, flags=re.S)
html = re.sub(r"<p><strong>(Figure \d+\.)</strong>", r'<p class="cap"><strong>\1</strong>', html)
# keep each figure on the same page as its caption
html = re.sub(r'(<p>\s*<img class="fig[^>]*>\s*</p>)\s*(<p class="cap">.*?</p>)', r'<div class="fb">\1\2</div>', html, flags=re.S)
# plain-text exponents such as ^(1/0.849) and ^(L/12) become superscripts
html = re.sub(r"\^\(([^()]*)\)", r"<sup>\1</sup>", html)
html = re.sub(r"\^(\d+(?:\.\d+)?)", r"<sup>\1</sup>", html)
html = re.sub(r"<p><em>(Table \d+\..*?)</em></p>", r'<p class="tcap"><strong>\1</strong></p>', html)
html = re.sub(r"(<h2>References</h2>)(.*)$", lambda m: f'{m.group(1)}<div class="refs">{m.group(2)}</div>', html, flags=re.S)
css = f"""@page {{ size: A4; margin: 2.5cm 2.5cm 2.2cm 2.5cm; @bottom-center {{ content: counter(page); font: 9pt 'Times New Roman'; }} }}
body {{ font-family: 'Times New Roman', Times, serif; font-size: {PT}pt; line-height: 1.22; text-align: justify; color: #000; hyphens: auto; }}
h1 {{ font-size: {PT + 5}pt; text-align: center; margin: 0 0 4pt; }}
.authors {{ text-align: center; font-size: {PT}pt; margin: 0 0 12pt; }}
h2 {{ font-size: {PT + 1}pt; margin: 12pt 0 4pt; break-after: avoid; }}
h3 {{ font-size: {PT}pt; font-style: italic; margin: 9pt 0 3pt; break-after: avoid; }}
p {{ margin: 0 0 5pt; }} ul, ol {{ margin: 0 0 5pt; padding-left: 16pt; }} li {{ margin-bottom: 2pt; }}
.abstract {{ border-top: 1px solid #000; border-bottom: 1px solid #000; padding: 4pt 0 2pt; margin-bottom: 10pt; font-size: {PT - 1}pt; }}
.abstract h2 {{ margin-top: 2pt; }}
img.fig {{ display: block; width: 74%; margin: 6pt auto 2pt; break-inside: avoid; }} img.fig.wide {{ width: 100%; }}
p.cap {{ font-size: {PT - 1.5}pt; text-align: center; margin: 0 6% 9pt; }}
p.tcap {{ font-size: {PT - 1.5}pt; margin: 8pt 0 2pt; break-after: avoid; }}
table {{ border-collapse: collapse; width: 100%; font-size: {PT - 2}pt; margin: 0 0 9pt; break-inside: avoid; text-align: left; }}
th {{ border-top: 1.2px solid #000; border-bottom: 0.8px solid #000; padding: 2pt 4pt; }}
td {{ padding: 2pt 4pt; vertical-align: top; }} tr:last-child td {{ border-bottom: 1.2px solid #000; }}
.refs p {{ font-size: {PT - 1.5}pt; padding-left: 14pt; text-indent: -14pt; margin-bottom: 2.5pt; text-align: left; }}
em {{ font-style: italic; }} .fb {{ break-inside: avoid; }}"""
out = f"""<!doctype html><html><head><meta charset="utf-8"><title>{title.lstrip('# ').strip()}</title><style>{css}</style></head>
<body><h1>{title.lstrip('# ').strip()}</h1><p class="authors">{AUTHORS}<br>International Operations and Global Supply Chain · Luiss · 2026</p>{html}</body></html>"""
open("paper/paper_15p.html", "w", encoding="utf8").write(out)
print("written paper/paper_15p.html", len(out) // 1024, "KB")
