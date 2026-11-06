"""本地推理 Demo：用标准库起一个网页，加载 SFT 后的 124M 模型。

用法：
    python scripts/webapp.py            # 默认 http://127.0.0.1:7860
浏览器打开后填 Summary / Words / Features，点"生成故事"。

为了给报告截图，也支持 GET 直出：
    /?summary=...&words=...&features=...&temp=0.7&n=160&auto=1
"""
import argparse
import html
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, ".")

import torch
import tiktoken

from src.configs import GPTConfig
from src.model import build_model

ENC = tiktoken.get_encoding("gpt2")
LOCK = threading.Lock()
STATE = {}

DEFAULT = {
    "summary": "Tom is afraid of the dark, but his sister helps him.",
    "words": "dark, sister, brave",
    "features": "Dialogue, MoralValue",
    "temp": "0.7",
    "n": "160",
}

PAGE = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>TinyStories GPT · 本地推理</title>
<style>
  :root {{ --ink:#1c2430; --mut:#6b7785; --line:#e3e8ee; --bg:#f6f8fa; --acc:#2f6fed; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--ink);
         font-family:"Microsoft YaHei","Segoe UI",system-ui,sans-serif; }}
  .wrap {{ max-width:900px; margin:36px auto 60px; padding:0 20px; }}
  .head {{ display:flex; align-items:baseline; gap:12px; }}
  h1 {{ font-size:21px; margin:0 0 4px; letter-spacing:.2px; }}
  .sub {{ color:var(--mut); font-size:13px; }}
  .badge {{ margin-left:auto; font-size:12px; color:#0a7b4f; background:#e7f6ee;
            border:1px solid #bfe6d2; padding:4px 10px; border-radius:999px; }}
  .card {{ background:#fff; border:1px solid var(--line); border-radius:14px;
           padding:22px 24px; margin-top:18px; box-shadow:0 1px 3px rgba(16,24,40,.04); }}
  label {{ display:block; font-size:13px; color:var(--mut); margin:12px 0 6px; }}
  input[type=text], textarea {{ width:100%; border:1px solid var(--line); border-radius:9px;
      padding:10px 12px; font-size:14px; font-family:inherit; background:#fbfcfd; }}
  textarea {{ resize:vertical; }}
  .row {{ display:flex; gap:18px; align-items:center; margin-top:14px; flex-wrap:wrap; }}
  .row input[type=range] {{ flex:1; min-width:200px; }}
  .val {{ font-variant-numeric:tabular-nums; font-size:13px; color:var(--ink); width:44px; }}
  button {{ margin-top:16px; background:var(--acc); color:#fff; border:0; border-radius:9px;
           padding:11px 20px; font-size:14px; cursor:pointer; }}
  button:hover {{ background:#255fd0; }}
  .story {{ margin-top:8px; padding:18px 20px; background:#fbfcfd; border:1px solid var(--line);
           border-radius:10px; font-family:Georgia,"Times New Roman",serif; font-size:16.5px;
           line-height:1.75; white-space:pre-wrap; }}
  .prompt {{ font-family:ui-monospace,Consolas,monospace; font-size:13px; color:#38424f;
            background:#f2f5f8; border-radius:8px; padding:12px 14px; white-space:pre-wrap; }}
  .meta {{ margin-top:10px; font-size:12px; color:var(--mut); font-variant-numeric:tabular-nums; }}
</style></head><body><div class="wrap">
  <div class="head">
    <div><h1>TinyStories GPT</h1><div class="sub">124M decoder-only Transformer · 本地推理 · RTX 4060 Laptop</div></div>
    <div class="badge">{device}</div>
  </div>

  <form class="card" method="post" action="/generate">
    <label>Summary（一句话概括）</label>
    <input type="text" name="summary" value="{summary}">
    <label>Words（关键词，逗号分隔）</label>
    <input type="text" name="words" value="{words}">
    <label>Features（风格标签）</label>
    <input type="text" name="features" value="{features}">
    <div class="row">
      <span style="font-size:13px;color:var(--mut)">Temperature</span>
      <input type="range" name="temp" min="0.1" max="1.4" step="0.1" value="{temp}"
             oninput="this.nextElementSibling.textContent=this.value">
      <span class="val">{temp}</span>
      <span style="font-size:13px;color:var(--mut)">长度</span>
      <input type="range" name="n" min="60" max="400" step="20" value="{n}"
             oninput="this.nextElementSibling.textContent=this.value">
      <span class="val">{n}</span>
    </div>
    <button type="submit">生成故事</button>
  </form>
  {result}
</div></body></html>"""

RESULT = """  <div class="card">
    <div class="prompt">{prompt}</div>
    <div class="story">{story}</div>
    <div class="meta">temperature {temp} · top-k 50 · {tokens} tokens · {tps:.0f} tok/s · KV cache</div>
  </div>"""


def build_prompt(summary, words, features):
    return (f"Summary: {summary}\nWords: {words}\nFeatures: {features}\nStory:")


@torch.no_grad()
def generate(prompt, temp, n):
    ids = ENC.encode(prompt, allowed_special={"<|endoftext|>"})
    idx = torch.tensor([ids], dtype=torch.long, device="cuda")
    t0 = time.perf_counter()
    with LOCK:
        out = STATE["model"].generate(idx, max_new_tokens=n, temperature=temp, top_k=50)
    dt = time.perf_counter() - t0
    text = ENC.decode(out[0, len(ids):].tolist())
    return text, n, n / dt


def render(params, result=None):
    d = dict(DEFAULT)
    d.update({k: v for k, v in params.items() if k in d and v})
    page = PAGE.format(
        device=STATE["device"], summary=html.escape(d["summary"]),
        words=html.escape(d["words"]), features=html.escape(d["features"]),
        temp=html.escape(d["temp"]), n=html.escape(d["n"]), result=result or "",
    )
    return page


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _reply(self, body, code=200):
        data = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
        result = None
        if q.get("auto"):
            result = self._run(q)
        self._reply(render(q, result))

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        q = {k: v[0] for k, v in parse_qs(body).items()}
        self._reply(render(q, self._run(q)))

    def _run(self, q):
        prompt = build_prompt(q.get("summary", DEFAULT["summary"]),
                              q.get("words", DEFAULT["words"]),
                              q.get("features", DEFAULT["features"]))
        temp = float(q.get("temp", 0.7))
        n = int(q.get("n", 160))
        text, tokens, tps = generate(prompt, temp, n)
        return RESULT.format(prompt=html.escape(prompt), story=html.escape(text),
                             temp=temp, tokens=tokens, tps=tps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="models/sft-124m/best.pt")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"])
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    STATE["model"] = model
    STATE["device"] = f"{device} · step {ck.get('step', '?')}"

    print(f"loaded {args.ckpt} ({sum(p.numel() for p in model.parameters())/1e6:.1f}M) on {device}")
    print(f"open http://{args.host}:{args.port}")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
