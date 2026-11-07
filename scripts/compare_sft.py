"""SFT 前后同一个指令 prompt 的生成对比。

    python scripts/compare_sft.py
    python scripts/compare_sft.py --n 160 --temperature 0.8 --top-k 50

产物：outputs/samples/sft_compare.txt（同时打印到控制台）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configs import GPTConfig  # noqa: E402
from src.model import build_model  # noqa: E402


PROMPTS = [
    "Summary: A little girl learns to share her toys with her friend.\n"
    "Words: share, toys, friend\nFeatures: Dialogue, MoralValue\nStory:",

    "Summary: A brave rabbit finds a lost kite in the forest.\n"
    "Words: rabbit, kite, forest\nFeatures: Dialogue\nStory:",

    "Summary: Tom is afraid of the dark, but his sister helps him.\n"
    "Words: dark, sister, brave\nFeatures: Dialogue, MoralValue\nStory:",
]


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"]) if isinstance(ck["cfg"], dict) else ck["cfg"]
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="models/124m-main/best.pt")
    ap.add_argument("--sft", default="models/sft-124m/best.pt")
    ap.add_argument("--n", type=int, default=140)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/samples/sft_compare.txt")
    ap.add_argument("--label-base", default="预训练（未 SFT）")
    ap.add_argument("--label-sft", default="SFT 之后")
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    tok = lambda s: torch.tensor([enc.encode_ordinary(s)], device=args.device)  # noqa: E731

    models = {args.label_base: load(args.base, args.device),
              args.label_sft: load(args.sft, args.device)}

    lines: list[str] = []
    for i, prompt in enumerate(PROMPTS, 1):
        lines.append(f"\n{'=' * 72}\nPrompt {i}:\n{prompt}\n{'=' * 72}")
        for name, model in models.items():
            torch.manual_seed(args.seed)  # 同一随机种子，排除采样噪声
            out = model.generate(tok(prompt), args.n, args.temperature, args.top_k)
            text = enc.decode(out[0].tolist())
            lines.append(f"\n----- {name} -----\n{text}")

    text = "\n".join(lines)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    print(f"\n已保存 {args.out}")


if __name__ == "__main__":
    main()
