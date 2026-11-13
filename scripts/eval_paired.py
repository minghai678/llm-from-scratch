"""成对评估：在同一批固定验证窗口上比较多个 checkpoint。

普通评估只报一个平均 loss，回答不了"两个模型的差距是不是稳定"。
这里对每个 checkpoint 记录**逐 batch** 的 loss，于是可以做配对检验：
同一批数据上两个模型 loss 之差的标准误，远小于各自均值单独的标准误。

    # 124M 基线 vs modern（预训练）
    python scripts/eval_paired.py \
        --ckpts models/124m-main/best.pt models/124m-modern/best.pt \
        --labels 基线 modern --batches 256 --out outputs/paired_124m.json

    # 30M 五个消融变体（第一个是参照）
    python scripts/eval_paired.py --ckpts models/ablate-baseline/best.pt \
        models/ablate-rope/best.pt models/ablate-rmsnorm/best.pt \
        models/ablate-swiglu/best.pt models/ablate-modern/best.pt \
        --labels baseline rope rmsnorm swiglu modern --batches 256 \
        --out outputs/paired_ablation.json

    # SFT 两个模型（--sft 会读 sft_val.bin/.mask，只对故事正文算 loss）
    python scripts/eval_paired.py --sft \
        --ckpts models/sft-124m/best.pt models/sft-124m-modern/best.pt \
        --labels 基线+SFT modern+SFT --batches 256 --out outputs/paired_sft.json

输出 JSON 里保存逐 batch loss，后续可复查或做别的检验。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.configs import GPTConfig                     # noqa: E402
from src.data import SFTDataset, TokenDataset        # noqa: E402
from src.model import build_model                    # noqa: E402


# ---------------------------------------------------------------- 统计工具
def _betacf(a: float, b: float, x: float) -> float:
    """不完全 beta 函数的连分式（Numerical Recipes, 6.4）。"""
    tiny = 1e-30
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    bt = math.exp(lbeta + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_pvalue(t: float, df: int) -> float:
    """双侧 t 检验 p 值：P(|T_df| > |t|)。"""
    if df <= 0 or not math.isfinite(t):
        return float("nan")
    return _betai(df / 2.0, 0.5, df / (df + t * t))


def sign_test(deltas: np.ndarray) -> tuple[int, float]:
    """符号检验：忽略恰好为 0 的样本，双侧二项检验。"""
    d = deltas[deltas != 0]
    n = len(d)
    if n == 0:
        return 0, float("nan")
    k = int((d < 0).sum())
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2.0 ** n
    return k, min(1.0, 2.0 * tail)


def bootstrap_ci(deltas: np.ndarray, rng: np.random.Generator, n_boot: int = 10000):
    idx = rng.integers(0, len(deltas), size=(n_boot, len(deltas)))
    means = deltas[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- 评估
@torch.no_grad()
def eval_losses(model, data, offsets: np.ndarray, batch_size: int, device: str,
                amp: bool) -> list[float]:
    """在 offsets 上逐 batch 算 loss，返回长度 = ceil(len(offsets)/batch_size) 的列表。"""
    model.eval()
    out: list[float] = []
    for i in range(0, len(offsets), batch_size):
        sel = offsets[i:i + batch_size]
        if len(sel) == 0:
            break
        x, y = data.get_batch_at(sel)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp):
            _, loss = model(x, y)
        out.append(loss.item())
    return out


def load_model(path: str, device: str):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**ck["cfg"]) if isinstance(ck["cfg"], dict) else ck["cfg"]
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    step = ck.get("step", 0)
    del ck
    return model, cfg, step


def main() -> None:
    ap = argparse.ArgumentParser(description="成对评估多个 checkpoint")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--batches", type=int, default=256, help="验证 batch 数（越多 CI 越窄）")
    ap.add_argument("--batch-size", type=int, default=0, help="0 表示按规模自动（30m=8，124m=4）")
    ap.add_argument("--block-size", type=int, default=0, help="0 表示用 checkpoint 的 block_size；短跑模型可传训练时的 seq_len")
    ap.add_argument("--sft", action="store_true")
    ap.add_argument("--data-dir", default="data/processed")
    ap.add_argument("--out", default="outputs/paired.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if len(args.ckpts) < 2:
        raise SystemExit("至少给两个 checkpoint 才能做配对比较")
    labels = args.labels or [Path(p).parent.name for p in args.ckpts]
    if len(labels) != len(args.ckpts):
        raise SystemExit("--labels 数量必须与 --ckpts 一致")

    device = args.device
    amp = device == "cuda"
    ref_model, cfg, _ = load_model(args.ckpts[0], device)
    bs = args.batch_size or (8 if cfg.n_layer <= 6 else 4)
    block = args.block_size or cfg.block_size

    # 两个模型必须看完全相同的窗口，否则不是配对比较
    if args.sft:
        data = SFTDataset(f"{args.data_dir}/sft_val.bin",
                          f"{args.data_dir}/sft_val.mask", block, device)
    else:
        data = TokenDataset(f"{args.data_dir}/val.bin", block, device)
    offsets = data.eval_offsets(args.batches * bs)

    results: dict[str, dict] = {}
    for label, path in zip(labels, args.ckpts):
        if label == labels[0]:
            model, _, step = ref_model, cfg, 0
        else:
            model, _, step = load_model(path, device)
        losses = eval_losses(model, data, offsets, bs, device, amp)
        results[label] = {
            "ckpt": path,
            "step": step,
            "losses": [round(v, 6) for v in losses],
            "mean": float(np.mean(losses)),
            "se": float(np.std(losses, ddof=1) / math.sqrt(len(losses))),
            "n_batches": len(losses),
        }
        if label != labels[0]:
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

    ref = np.asarray(results[labels[0]]["losses"])
    rng = np.random.default_rng(0)
    comparisons = []
    print(f"\n参照：{labels[0]}  {results[labels[0]]['mean']:.4f} "
          f"± {results[labels[0]]['se']:.4f} (SE, n={len(ref)} batches)\n")
    print(f"{'模型':<16} {'mean':>8} {'Δ':>9} {'SE(Δ)':>8} {'t':>7} {'p':>9} "
          f"{'95% CI':>20} {'逐batch胜率':>10}")
    print("-" * 96)
    for label in labels[1:]:
        cur = np.asarray(results[label]["losses"])
        d = cur - ref
        n = len(d)
        mean_d = float(d.mean())
        se_d = float(d.std(ddof=1) / math.sqrt(n))
        t = mean_d / se_d if se_d > 0 else float("nan")
        p = t_pvalue(t, n - 1)
        lo, hi = bootstrap_ci(d, rng)
        win = float((d < 0).mean())
        sign_wins, sign_p = sign_test(d)
        comparisons.append({
            "a": label,
            "b": labels[0],
            "delta": mean_d,
            "se": se_d,
            "t": float(t),
            "p": float(p),
            "ci95": [lo, hi],
            "win_rate": win,
            "sign_wins": sign_wins,
            "sign_p": float(sign_p),
            "n": n,
        })
        print(f"{label:<16} {results[label]['mean']:8.4f} {mean_d:+9.4f} {se_d:8.4f} "
              f"{t:7.2f} {p:9.2e} [{lo:+.4f}, {hi:+.4f}] {win*100:9.1f}%")
        print(f"{'':16} 逐 batch 胜率 {win*100:.1f}%（{int((d < 0).sum())}/{n}），"
              f"符号检验 p={sign_p:.2e}，bootstrap 95% CI [{lo:+.4f}, {hi:+.4f}]")

    payload = {
        "batches": args.batches,
        "batch_size": bs,
        "sft": bool(args.sft),
        "block_size": block,
        "reference": labels[0],
        "results": results,
        "comparisons": comparisons,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
