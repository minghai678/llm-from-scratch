"""复刻训练循环的吞吐测试：bs x accum x seq 与真实训练完全一致。

单步 micro-benchmark 会把 optimizer 开销算进每个 micro-batch，和训练的
（8 个 micro-batch 才更新一次）不是一回事。这里按训练口径计时：
每 accum 个 micro-batch 才做一次 optimizer.step()，数据也从 train.bin 取。

    python scripts/bench_train_step.py --steps 20
    python scripts/bench_train_step.py --configs baseline modern --batch-size 2 --grad-accum 16
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configs import describe, get_config  # noqa: E402
from src.data import TokenDataset  # noqa: E402
from src.model import build_model  # noqa: E402

CONFIGS = {
    "baseline": {},
    "modern": {"pos_emb": "rope", "norm": "rmsnorm", "mlp": "swiglu"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="124m", choices=["30m", "124m"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=20, help="optimizer 更新次数")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    data = TokenDataset(f"{args.data_dir}/train.bin", args.seq_len, args.device)
    gen = torch.Generator().manual_seed(0)
    tokens = args.batch_size * args.grad_accum * args.seq_len
    print(f"{args.model}  {args.batch_size}x{args.grad_accum}x{args.seq_len} "
          f"= {tokens/1024:.0f}K tokens/step, {args.steps} 次更新\n")
    print(f"{'变体':<10} {'tok/s':>8} {'s/step':>8} {'峰值显存':>9}")
    print("-" * 40)
    for name in args.configs:
        cfg = get_config(args.model, **CONFIGS[name])
        torch.manual_seed(0)
        model = build_model(cfg).to(args.device)
        opt = model.configure_optimizers(weight_decay=0.1, lr=6e-4, betas=(0.9, 0.95))
        torch.cuda.reset_peak_memory_stats()
        t0 = 0.0
        for step in range(args.warmup + args.steps):
            if step == args.warmup:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
            for _ in range(args.grad_accum):
                x, y = data.get_batch(args.batch_size, gen)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    _, loss = model(x, y)
                (loss / args.grad_accum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / args.steps
        print(f"{name:<10} {tokens/dt:>8.0f} {dt:>8.2f} {torch.cuda.max_memory_allocated()/2**30:>8.2f}G")
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
