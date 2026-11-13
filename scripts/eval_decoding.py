"""解码参数扫描：温度与 top-p 对指令遵循、格式与多样性的影响。

固定 8 个 prompt × 10 个种子 = 80 条生成，逐条统计：
  - kw：关键词召回（pooled）；
  - all：三个关键词全中；
  - fmt：是否直接进入正文；
  - len：生成长度；
  - d2：distinct-2（不同二元组 / 总二元组，越高越不重复）；
  - rep4：4-gram 重复率（1 − distinct-4）。

    python scripts/eval_decoding.py --out outputs/decoding.json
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

SETTINGS = [
    ("T=0.3, top-k 50", dict(temperature=0.3, top_k=50, top_p=None)),
    ("T=0.7, top-k 50", dict(temperature=0.7, top_k=50, top_p=None)),
    ("T=0.8, top-k 50", dict(temperature=0.8, top_k=50, top_p=None)),
    ("T=1.0, top-k 50", dict(temperature=1.0, top_k=50, top_p=None)),
    ("T=0.8, top-p 0.9", dict(temperature=0.8, top_k=0, top_p=0.9)),
    ("T=0.8, 无截断", dict(temperature=0.8, top_k=0, top_p=None)),
]


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"]) if isinstance(ck["cfg"], dict) else ck["cfg"]
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


def distinct(ids: list[int], n: int) -> float:
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["models/sft-124m/best.pt", "models/sft-124m-modern/best.pt"])
    ap.add_argument("--labels", nargs="+", default=["基线 + SFT", "modern + SFT"])
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/decoding.json")
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    out: dict = {"n": args.n, "seeds": args.seeds, "settings": [s[0] for s in SETTINGS], "models": {}}

    for label, path in zip(args.labels, args.ckpts):
        model = load(path, args.device)
        out["models"][label] = {}
        print(f"\n== {label} ==")
        print(f"{'setting':>18} | {'kw':>10} | {'all':>8} | {'fmt':>6} | {'len':>6} | {'d2':>6} | {'rep4':>6}")
        for name, kw in SETTINGS:
            kw_hit = kw_tot = all_hit = fmt_ok = 0
            lens, d2s, rep4s = [], [], []
            items = []
            for ci, (summary, words, keys) in enumerate(CASES):
                prompt = f"Summary: {summary}\nWords: {words}\nFeatures: Dialogue, MoralValue\nStory:"
                ids = enc.encode_ordinary(prompt)
                for seed in args.seeds:
                    torch.manual_seed(seed)
                    row = model.generate(torch.tensor([ids], device=args.device), args.n,
                                         kw["temperature"], kw["top_k"], kw["top_p"])
                    gen = row[0, len(ids):].tolist()
                    text = enc.decode(gen).lower()
                    hits = [int(k in text) for k in keys]
                    fmt = int(not text.lstrip().startswith(("summary:", "words:", "features:")))
                    kw_hit += sum(hits)
                    kw_tot += len(hits)
                    all_hit += int(all(hits))
                    fmt_ok += fmt
                    lens.append(len(gen))
                    d2s.append(distinct(gen, 2))
                    rep4s.append(1.0 - distinct(gen, 4))
                    items.append({"case": ci, "seed": seed, "hits": hits,
                                  "all_hit": int(all(hits)), "fmt_ok": fmt,
                                  "length": len(gen), "d2": round(d2s[-1], 4)})
            rec = {
                "kw_hit": kw_hit, "kw_total": kw_tot, "kw_recall": kw_hit / kw_tot,
                "all_hit": all_hit, "all_rate": all_hit / len(items),
                "fmt_ok": fmt_ok, "n": len(items),
                "len_mean": sum(lens) / len(lens),
                "d2_mean": sum(d2s) / len(d2s),
                "rep4_mean": sum(rep4s) / len(rep4s),
                "items": items,
            }
            out["models"][label][name] = rec
            print(f"{name:>18} | {kw_hit:>4}/{kw_tot:<4} | {all_hit:>2}/{len(items):<4} | "
                  f"{fmt_ok:>2}/{len(items):<2} | {rec['len_mean']:>6.1f} | {rec['d2_mean']:>6.3f} | {rec['rep4_mean']:>6.3f}")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {p}")


if __name__ == "__main__":
    main()
