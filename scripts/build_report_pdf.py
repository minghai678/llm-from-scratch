#!/usr/bin/env python
"""Render docs/报告正文.md to print-ready HTML and PDF (Edge headless)."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
SRC = (Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "报告正文.md").resolve()
PDF = (Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "报告正文.pdf").resolve()
HTML = ROOT / "outputs" / "report.html"
EDGE = Path(r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")

text = SRC.read_text(encoding="utf-8")
math = []

def stash(m):
    s = m.group(0).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    math.append(s)
    return "\x00MATH%d\x00" % (len(math) - 1)

text = re.sub(r"\$\$(.+?)\$\$", stash, text, flags=re.S)
text = re.sub(r"(?<!\\)\$(?!\$)([^\n$]+?)(?<!\\)\$", stash, text)

body = markdown.markdown(text, extensions=["tables", "fenced_code", "sane_lists"])
for i, m in enumerate(math):
    body = body.replace("\x00MATH%d\x00" % i, m)
body = re.sub(r"<p><strong>(图 \d+|表 \d+)", r'<p class="cap"><strong>\1', body)

def wrap_tables(html):
    out, pos = [], 0
    while True:
        i = html.find('<p class="cap">', pos)
        if i < 0:
            break
        j = html.find("</p>", i)
        if j < 0:
            break
        inner = html[i + len('<p class="cap">'):j]
        k = j + 4
        while k < len(html) and html[k].isspace():
            k += 1
        if inner.startswith("<strong>表") and html.startswith("<table>", k):
            end = html.find("</table>", k)
            if end > 0:
                end += len("</table>")
                out.append(html[pos:i])
                seg = html[i:end]
                cls = "tbl tall" if seg.count("<tr>") >= 12 else "tbl"
                out.append('<div class="%s">' % cls + seg + "</div>")
                pos = end
                continue
        out.append(html[pos:j + 4])
        pos = j + 4
    out.append(html[pos:])
    return "".join(out)

body = wrap_tables(body)

CSS = """
@page { size: A4; margin: 14mm 15mm 13mm 15mm; }
html { -webkit-print-color-adjust: exact; }
body { font-family: "Microsoft YaHei", "Segoe UI", sans-serif; font-size: 9.9pt;
       line-height: 1.55; color: #111; margin: 0; }
h1 { font-size: 19pt; text-align: center; margin: 0 0 6pt; line-height: 1.4; }
h2 { font-size: 14.5pt; margin: 14pt 0 7pt; padding-bottom: 3pt; border-bottom: 1.5px solid #333;
     break-before: auto; }
h2:first-of-type { break-before: auto; }
h3 { font-size: 11.8pt; margin: 9pt 0 3.5pt; color: #1a3d6d; break-after: avoid; }
h4 { font-size: 10.8pt; margin: 10pt 0 4pt; }
p { margin: 0 0 4.2pt; text-align: justify; }
ul, ol { margin: 0 0 7pt; padding-left: 20pt; }
li { margin-bottom: 2pt; }
img { display: block; max-width: 74%; max-height: 108mm; width: auto; margin: 6pt auto 3pt; }
p.cap { text-align: center; font-size: 9pt; line-height: 1.5; margin: 2pt 8pt 8pt;
        color: #222; }
p.cap strong { color: #000; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 8pt; font-size: 8.2pt;
        line-height: 1.45; break-inside: avoid; }
th, td { border: 0.6pt solid #999; padding: 2pt 3.6pt; vertical-align: top; }
th { background: #e8eef6; font-weight: 600; text-align: center; white-space: nowrap; }
div.tbl { break-inside: avoid; margin: 6pt 0 10pt; }
div.tbl.tall, div.tbl.tall table { break-inside: auto; }
div.tbl.tall table { font-size: 7.9pt; line-height: 1.35; }
div.tbl.tall th, div.tbl.tall td { padding: 1.6pt 3pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
div.tbl p.cap { margin: 0 0 4pt; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt;
       background: #f4f4f4; padding: 0 2pt; }
pre { background: #f6f6f6; border: 0.6pt solid #ddd; padding: 5pt 7pt; font-size: 8.2pt;
      line-height: 1.45; white-space: pre-wrap; break-inside: auto; }
pre code { background: none; padding: 0; }
blockquote { margin: 6pt 0; padding: 2pt 10pt; border-left: 2.5pt solid #bbb; color: #444; }
hr { border: none; border-top: 0.6pt solid #bbb; margin: 10pt 0; }
mjx-container[display="true"] { margin: 6pt 0 !important; }
"""

html = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>在 8 GB 显存上从零训练一个 124M 语言模型</title>
<script>
window.MathJax = {
  tex: {inlineMath: [['$','$']], displayMath: [['$$','$$']], processEscapes: true},
  svg: {fontCache: 'global'},
  options: {skipHtmlTags: ['script','noscript','style','textarea','pre','code']}
};
</script>
<script id="MathJax-script" async
  src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>%s</style></head><body>
%s
</body></html>""" % (CSS, body)

HTML.write_text(html, encoding="utf-8")
cmd = [str(EDGE), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
       "--no-first-run", "--no-default-browser-check",
       "--user-data-dir=" + tempfile.mkdtemp(prefix="edgeprint-"),
       "--virtual-time-budget=120000", "--print-to-pdf=" + str(PDF), HTML.as_uri()]
print("running:", " ".join(cmd[:3]), "...")
r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
print("edge exit", r.returncode)
if r.returncode != 0:
    print(r.stderr[-2000:])
try:
    import fitz
    d = fitz.open(PDF)
    n = d.page_count
    for i, page in enumerate(d):
        label = "第 %d 页 / 共 %d 页" % (i + 1, n)
        w = fitz.get_text_length(label, fontname="china-s", fontsize=8.5)
        page.insert_text(((page.rect.width - w) / 2, page.rect.height - 24), label,
                         fontsize=8.5, fontname="china-s", color=(0.42, 0.42, 0.42))
    src = SRC.read_text(encoding="utf-8")
    src = re.sub(r"```.*?```", "", src, flags=re.S)
    toc, last = [], 1
    for hashes, title in re.findall(r"^(#{1,3})\s+(.+)$", src, flags=re.M):
        t = re.sub(r"[*`]", "", title).strip()
        key = re.sub(r"\s+", "", t)[:10]
        lvl = len(hashes)
        if toc and lvl > toc[-1][0] + 1:
            lvl = toc[-1][0] + 1
        for p in range(last - 1, n):
            if key and key in re.sub(r"\s+", "", d[p].get_text()):
                toc.append([lvl, t, p + 1])
                last = p + 1
                break
    if toc:
        d.set_toc(toc)
    d.set_metadata({"title": "在 8 GB 显存上从零训练一个 124M 语言模型",
                    "author": "具身智能基础（2026）· 作业三",
                    "subject": "预训练、同预算消融与指令微调",
                    "keywords": "小语言模型; 配对评估; 显存墙; 消融实验"})
    d.saveIncr()
    print("toc", len(toc))
    print("pages", n, "bytes", PDF.stat().st_size)
except Exception as e:
    print("pdf bytes", PDF.stat().st_size if PDF.exists() else 0, "fitz:", e)