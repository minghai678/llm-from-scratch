"""从训练日志画 loss 曲线（纯 CPU，训练进行中也能跑）。

    python scripts/plot_metrics.py                       # 画所有 run
    python scripts/plot_metrics.py --runs 124m-main      # 只画一个
    python scripts/plot_metrics.py --smooth 50

图标用英文，避免 matplotlib 缺中文字体时出现方框。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Windows 自带中文字体；找不到就退回英文标签，不会画出一堆方框
_ZH_FONT = None
for _f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(_f).exists():
        matplotlib.font_manager.fontManager.addfont(_f)
        _ZH_FONT = matplotlib.font_manager.FontProperties(fname=_f).get_name()
        matplotlib.rcParams["axes.unicode_minus"] = False
        break


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def smooth(values, k: int):
    if k <= 1 or len(values) < k:
        return values
    out, acc = [], 0.0
    for i, v in enumerate(values):
        acc += v
        if i >= k:
            acc -= values[i - k]
        out.append(acc / min(i + 1, k))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log-dir", default="outputs/logs")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--runs", nargs="*", default=None, help="只画这些 run 目录名")
    ap.add_argument("--smooth", type=int, default=20, help="训练 loss 滑动平均窗口（步）")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    args = ap.parse_args()

    zh = args.lang == "zh" and _ZH_FONT is not None
    if zh:
        matplotlib.rcParams["font.family"] = _ZH_FONT
    lab = {
        "train_title": "训练损失（细线原始值，粗线滑动平均）" if zh else "Train loss (raw vs smoothed)",
        "val_title": "验证损失" if zh else "Validation loss",
        "step": "步数" if zh else "step",
        "loss": "损失（nats/token）" if zh else "loss (nats/token)",
        "val": "验证损失" if zh else "val loss",
    }

    log_root = Path(args.log_dir)
    runs = [d for d in sorted(log_root.iterdir()) if (d / "train.jsonl").exists()]
    if args.runs:
        runs = [d for d in runs if d.name in args.runs]
    if not runs:
        raise SystemExit(f"{log_root} 下没有找到 train.jsonl")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for run in runs:
        rows = load_jsonl(run / "train.jsonl")
        steps = [r["step"] for r in rows if "loss" in r]
        losses = [r["loss"] for r in rows if "loss" in r]
        if not steps:
            continue
        axes[0].plot(steps, losses, alpha=0.28, linewidth=0.8, color="tab:blue")
        axes[0].plot(steps, smooth(losses, args.smooth), linewidth=1.8,
                     label=f"{run.name} (train)")

        v_steps = [r["step"] for r in rows if "val_loss" in r]
        v_loss = [r["val_loss"] for r in rows if "val_loss" in r]
        if v_steps:
            axes[1].plot(v_steps, v_loss, "o-", markersize=3.5, label=run.name)
            for s, v in zip(v_steps[-1:], v_loss[-1:]):
                axes[1].annotate(f"{v:.3f}", (s, v), textcoords="offset points",
                                 xytext=(4, 6), fontsize=8)

    axes[0].set_title(lab["train_title"])
    axes[0].set_xlabel(lab["step"])
    axes[0].set_ylabel(lab["loss"])
    axes[1].set_title(lab["val_title"])
    axes[1].set_xlabel(lab["step"])
    axes[1].set_ylabel(lab["val"])
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()

    png = out_dir / "loss_curves.png"
    fig.savefig(png, dpi=160)
    print(f"已保存 {png}")

    # 每个 run 打一张汇总表
    for run in runs:
        rows = load_jsonl(run / "train.jsonl")
        vals = [(r["step"], r["val_loss"], r.get("ppl")) for r in rows if "val_loss" in r]
        if not vals:
            continue
        print(f"\n{run.name}")
        for s, v, p in vals:
            print(f"  step {s:7d}  val_loss {v:.4f}" + (f"  ppl {p}" if p else ""))
        steps = [r["step"] for r in rows if "loss" in r]
        if steps:
            print(f"  已训 {max(steps)} 步")


if __name__ == "__main__":
    main()
