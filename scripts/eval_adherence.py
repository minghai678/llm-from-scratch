"""小样本指令遵循度评估：关键词命中 + 格式 + 长度。

生成任务没有标准答案，这里用三个可自动化的代理指标：
  - kw：Summary 里的关键词有多少出现在生成文本里（召回率）；
  - fmt：是否直接进入正文（不复读 Summary/Words/Features）；
  - len：生成到 EOT 或长度上限时的实际 token 数。

两个模型对同一个 case、同一个 seed 用的是同一段提示词与同一段随机数，
所以逐条结果可以配对。--out 写出的 JSON 交给 scripts/analyze_adherence.py
做配对检验（McNemar / 配对 bootstrap / 按 case 的符号翻转置换检验）。

    python scripts/eval_adherence.py --ckpts models/sft-124m/best.pt \
        models/sft-124m-modern/best.pt --labels 基线+SFT modern+SFT \
        --seeds 1 2 3 4 5 6 7 8 9 10 --out outputs/adherence.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configs import GPTConfig  # noqa: E402
from src.model import build_model  # noqa: E402

# (Summary, Words, 关键词)
CASES = [
    ("A little girl learns to share her toys with her friend.", "share, toys, friend", ["share", "toy", "friend"]),
    ("A brave rabbit finds a lost kite in the forest.", "rabbit, kite, forest", ["rabbit", "kite", "forest"]),
    ("Tom is afraid of the dark, but his sister helps him.", "dark, sister, brave", ["dark", "sister", "brave"]),
    ("A dog runs in the park with a red ball.", "dog, park, ball", ["dog", "park", "ball"]),
    ("A girl finds a lost cat near her house.", "girl, lost, cat", ["girl", "cat"]),
    ("A dragon guards a cave and makes a friend.", "dragon, cave, friend", ["dragon", "cave", "friend"]),
    ("A snowman comes alive in the winter.", "snowman, winter, scarf", ["snowman", "winter", "scarf"]),
    ("A boy finds a monster under his bed.", "boy, monster, bed", ["boy", "monster", "bed"]),
]


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"]) if isinstance(ck["cfg"], dict) else ck["cfg"]
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/adherence.json")
    ap.add_argument("--text-chars", type=int, default=400, help="JSON 里保存多少字符的生成文本")
    args = ap.parse_args()
    labels = args.labels or [Path(p).parent.name for p in args.ckpts]

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    print(f"{'model':>18} | {'kw recall':>9} | {'format':>6} | {'avg len':>7}")
    print("-" * 52)
    out: dict = {"n": args.n, "temperature": args.temperature, "top_k": args.top_k,
                 "seeds": args.seeds, "cases": [c[0] for c in CASES], "models": {}}
    for label, path in zip(labels, args.ckpts):
        model = load(path, args.device)
        kw_hit = kw_total = fmt_ok = total = 0
        lens: list[int] = []
        items: list[dict] = []
        for ci, (summary, words, keys) in enumerate(CASES):
            prompt = f"Summary: {summary}\nWords: {words}\nFeatures: Dialogue, MoralValue\nStory:"
            ids = enc.encode_ordinary(prompt)
            for seed in args.seeds:
                torch.manual_seed(seed)
                row = model.generate(torch.tensor([ids], device=args.device),
                                     args.n, args.temperature, args.top_k)
                text = enc.decode(row[0, len(ids):].tolist())
                low = text.lower()
                hits = [int(k in low) for k in keys]
                fmt = int(not low.lstrip().startswith(("summary:", "words:", "features:")))
                kw_hit += sum(hits)
                kw_total += len(hits)
                fmt_ok += fmt
                length = len(row[0]) - len(ids)
                lens.append(length)
                total += 1
                items.append({
                    "case": ci, "seed": seed, "keys": keys, "hits": hits,
                    "kw_recall": sum(hits) / len(hits), "all_hit": int(all(hits)),
                    "fmt_ok": fmt, "length": length,
                    "text": text[:args.text_chars],
                })
        out["models"][label] = {"ckpt": path, "items": items}
        print(f"{label:>18} | {kw_hit}/{kw_total} {kw_hit / kw_total:>7.2%} | "
              f"{fmt_ok}/{total} | {sum(lens) / len(lens):>7.1f}")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {p}")


if __name__ == "__main__":
    main()
