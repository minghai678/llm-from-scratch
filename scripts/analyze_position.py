"""逐位置验证损失：现代组件的收益是均匀的，还是集中在长距离位置上？

对同一组验证窗口、同一批 token，分别算每个位置（0..1023）的交叉熵，
再按 64 个位置一桶汇总。两个模型用同一 offset，因此可以逐 batch 配对。

    python scripts/analyze_position.py --out outputs/position_loss.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.configs import GPTConfig  # noqa: E402
from src.model import build_model  # noqa: E402


def load(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"]) if isinstance(ck["cfg"], dict) else ck["cfg"]
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(ck["model"])
    return model, cfg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["models/124m-main/best.pt", "models/124m-modern/best.pt"])
    ap.add_argument("--labels", nargs="+", default=["baseline", "modern"])
    ap.add_argument("--batches", type=int, default=128)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/position_loss.json")
    args = ap.parse_args()

    rng = np.random.default_rng(20261113)
    data = np.memmap(f"{args.data_dir}/val.bin", dtype=np.uint16, mode="r")
    offsets = rng.integers(0, len(data) - 1025, size=args.batches)

    per_model = {}
    for label, path in zip(args.labels, args.ckpts):
        model, cfg = load(path, args.device)
        T = cfg.block_size
        acc = np.zeros(T)
        per_batch = []
        with torch.no_grad():
            for off in offsets:
                chunk = torch.from_numpy(data[off:off + T + 1].astype(np.int64))
                x = chunk[:-1].unsqueeze(0).to(args.device)
                y = chunk[1:].unsqueeze(0).to(args.device)
                logits, _ = model(x, y)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), reduction="none")
                row = loss.view(1, T)[0].float().cpu().numpy()
                per_batch.append(row)
                acc += row
        per_batch = np.stack(per_batch)            # (batches, T)
        per_model[label] = {"mean_by_pos": (acc / args.batches).tolist(),
                            "batch_by_pos": per_batch}
        print(f"{label}: mean {per_batch.mean():.4f}, pos0 {per_batch[:, 0].mean():.3f}, "
              f"pos1023 {per_batch[:, -1].mean():.3f}")
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()

    a, b = args.labels[0], args.labels[1]
    diff = per_model[b]["batch_by_pos"] - per_model[a]["batch_by_pos"]   # per batch, per pos
    T = per_model[a]["batch_by_pos"].shape[1]
    bucket = 64
    edges = list(range(0, T, bucket))
    out = {"batches": args.batches, "block_size": T, "labels": [a, b], "buckets": []}
    print(f"\n{'位置':>10} | {'基线':>8} | {'modern':>8} | {'Δ':>8} | {'SE(Δ)':>7} | {'胜率':>6}")
    for e in edges:
        s = slice(e, min(e + bucket, T))
        ma = per_model[a]["mean_by_pos"]
        mb = per_model[b]["mean_by_pos"]
        ma_b = np.array(ma)[s].mean()
        mb_b = np.array(mb)[s].mean()
        d = diff[:, s].mean(axis=1)
        se = d.std(ddof=1) / np.sqrt(len(d))
        win = float((d < 0).mean())
        out["buckets"].append({"start": e, "end": min(e + bucket, T), "base": float(ma_b),
                               "modern": float(mb_b), "delta": float(d.mean()),
                               "se": float(se), "win": win})
        print(f"{e:>4}-{min(e + bucket, T) - 1:<5} | {ma_b:>8.4f} | {mb_b:>8.4f} | "
              f"{d.mean():>+8.4f} | {se:>7.4f} | {win:>6.1%}")

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {p}")


if __name__ == "__main__":
    main()
