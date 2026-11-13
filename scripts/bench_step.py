"""单步吞吐与显存基准：架构组件在 8GB 卡上的真实代价。

训练日志里的 tok/s 混入了数据加载、optimizer、eval；这里只测
一次 fwd+bwd+optimizer.step 的墙钟与峰值显存，把 124M 的 1.7x
吞吐差拆到组件上，并检查 batch 变小后能否回到快车道。

    python scripts/bench_step.py                     # 124M，bs 1/2/4
    python scripts/bench_step.py --model 30m --bs 8 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configs import describe, get_config  # noqa: E402
from src.model import build_model  # noqa: E402

CONFIGS = {
    "baseline": {},
    "rope": {"pos_emb": "rope"},
    "rmsnorm": {"norm": "rmsnorm"},
    "swiglu": {"mlp": "swiglu"},
    "modern": {"pos_emb": "rope", "norm": "rmsnorm", "mlp": "swiglu"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="124m", choices=["30m", "124m"])
    ap.add_argument("--bs", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    print(f"{describe(get_config(args.model))}  seq_len={args.seq_len}  iters={args.iters}（含 1 步 warmup）\n")
    print(f"{'变体':<10} {'batch':>5} {'tok/s':>8} {'ms/step':>8} {'峰值显存':>9} {'相对基线':>8}")
    print("-" * 58)
    ref: dict[int, float] = {}
    for name, extra in CONFIGS.items():
        cfg = get_config(args.model, **extra)
        torch.manual_seed(0)
        for bs in args.bs:
            model = build_model(cfg).to(args.device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
            x = torch.randint(0, cfg.vocab_size, (bs, args.seq_len), device=args.device)
            y = torch.randint(0, cfg.vocab_size, (bs, args.seq_len), device=args.device)
            torch.cuda.reset_peak_memory_stats()
            for i in range(args.warmup + args.iters):
                if i == args.warmup:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / args.iters
            tps = bs * args.seq_len / dt
            mem = torch.cuda.max_memory_allocated() / 2**30
            if name == "baseline":
                ref[bs] = tps
            rel = tps / ref[bs] if bs in ref else float("nan")
            print(f"{name:<10} {bs:>5} {tps:>8.0f} {dt * 1e3:>8.1f} {mem:>8.2f}G {rel:>8.2f}x")
            del model, opt, x, y
            torch.cuda.empty_cache()
        print()


if __name__ == "__main__":
    main()
