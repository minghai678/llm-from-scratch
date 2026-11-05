"""加载 checkpoint 生成文本（带 KV cache，流式输出）。

    # 单次生成
    python scripts/generate.py --ckpt models/30m-2k/ckpt.pt --prompt "Once upon a time" --n 120

    # 交互式续写（Ctrl-C 退出）
    python scripts/generate.py --ckpt models/30m-2k/ckpt.pt --interactive

    # 对比 KV cache 的加速比（同一 seed 下输出应完全一致）
    python scripts/generate.py --ckpt models/30m-2k/ckpt.pt --bench

训练期间若想跑，请加 --device cpu，避免和训练抢显存。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.configs import GPTConfig, describe     # noqa: E402
from src.model import GPT                        # noqa: E402


def load_model(path: str, device: str):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if "model" in ckpt:
        cfg = GPTConfig(**ckpt["cfg"])
        state = ckpt["model"]
        step = ckpt.get("step", 0)
    else:
        raise SystemExit(f"{path} 里没有 'model' 字段，不是本项目的 checkpoint")
    model = GPT(cfg).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, cfg, step


@torch.no_grad()
def stream(model, enc, prompt: str, n: int, temperature: float, top_k, top_p,
           device: str, use_cache: bool = True):
    ids = enc.encode_ordinary(prompt)
    if not ids:
        raise SystemExit("prompt 编码后为空")
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    print(prompt, end="", flush=True)

    gen: list[int] = []
    text = prompt
    t0 = time.time()
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    cur, past = seq, None
    for _ in range(n):
        if len(ids) + len(gen) >= model.cfg.block_size:
            break
        if use_cache:
            logits, past = model.forward_cached(cur, past)
        else:
            logits, _ = model(seq)                # 无缓存时必须喂完整上下文
        nxt = model._sample(logits[:, -1, :], temperature, top_k, top_p)
        gen.append(int(nxt.item()))
        seq = torch.cat((seq, nxt), dim=1)
        cur = nxt
        full = enc.decode(ids + gen)
        if len(full) > len(text):                 # 只在有新增字符时打印
            print(full[len(text):], end="", flush=True)
            text = full
    dt = max(time.time() - t0, 1e-9)
    print(f"\n\n[{len(gen)} tokens, {len(gen)/dt:.1f} tok/s, "
          f"{'KV cache' if use_cache else 'full recompute'}]")


@torch.no_grad()
def bench(model, enc, prompt: str, n: int, device: str) -> None:
    """同一份 prompt 分别用「缓存」和「全量重算」生成，比较速度与输出一致性。"""
    ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
    torch.manual_seed(0)
    t0 = time.time()
    out_cached = model.generate(ids, n, temperature=0.8, top_k=50, use_cache=True)
    t_cache = time.time() - t0
    torch.manual_seed(0)
    t0 = time.time()
    out_full = model.generate(ids, n, temperature=0.8, top_k=50, use_cache=False)
    t_full = time.time() - t0
    same = torch.equal(out_cached, out_full)
    print(f"cache   : {n/t_cache:6.1f} tok/s  ({t_cache:.2f}s)")
    print(f"recompute: {n/t_full:6.1f} tok/s  ({t_full:.2f}s)")
    print(f"加速比   : {t_full/t_cache:.2f}x   输出一致: {same}")
    if not same:
        print("  （不一致说明两种路径的采样随机性不同，不一定是 bug）")


def main() -> None:
    ap = argparse.ArgumentParser(description="从 checkpoint 生成文本")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", default="Once upon a time, there was a little girl named")
    ap.add_argument("--n", type=int, default=120, help="最多生成多少个 token")
    ap.add_argument("--temperature", type=float, default=0.8, help="0 表示贪心")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--interactive", action="store_true", help="逐行输入 prompt")
    ap.add_argument("--bench", action="store_true", help="对比 KV cache 加速比")
    ap.add_argument("--no-cache", dest="use_cache", action="store_false")
    args = ap.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    model, cfg, step = load_model(args.ckpt, device)
    enc = tiktoken.get_encoding("gpt2")
    print(f"{args.ckpt}  step {step}  {describe(cfg)}  "
          f"{model.num_params()/1e6:.1f}M 参数  device={device}\n")

    if args.bench:
        bench(model, enc, args.prompt, args.n, device)
        return

    if args.interactive:
        print("输入开头（空行退出）：")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                break
            stream(model, enc, line, args.n, args.temperature, args.top_k,
                   args.top_p, device, args.use_cache)
            print()
        return

    stream(model, enc, args.prompt, args.n, args.temperature, args.top_k,
           args.top_p, device, args.use_cache)


if __name__ == "__main__":
    main()
