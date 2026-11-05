"""把 outputs/ablation.json 画成消融对比图。

左图：各变体相对 baseline 的 val_loss 变化（负值 = 更好）；
右图：绝对 val_loss / PPL，方便和 baseline 直接比。

    python scripts/plot_ablation.py
    python scripts/plot_ablation.py --json outputs/ablation.json --out outputs/figures/ablation.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "rope": "RoPE",
    "rmsnorm": "RMSNorm",
    "swiglu": "SwiGLU",
    "modern": "modern（全换）",
}


def setup_font(lang: str) -> bool:
    for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(f).exists():
            matplotlib.font_manager.fontManager.addfont(f)
            matplotlib.rcParams["font.family"] = matplotlib.font_manager.FontProperties(fname=f).get_name()
            matplotlib.rcParams["axes.unicode_minus"] = False
            return lang == "zh"
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="outputs/ablation.json")
    ap.add_argument("--out", default="outputs/figures/ablation.png")
    ap.add_argument("--lang", default="zh", choices=["zh", "en"])
    args = ap.parse_args()
    zh = setup_font(args.lang)

    data = json.loads(Path(args.json).read_text(encoding="utf-8"))
    rows = data["results"]
    base = next(r for r in rows if r["variant"] == "baseline")
    variants = [r for r in rows if r["variant"] != "baseline"]
    names = [LABELS.get(r["variant"], r["variant"]) for r in variants]
    deltas = [r["best_val_loss"] - base["best_val_loss"] for r in variants]
    vals = [r["best_val_loss"] for r in variants]
    base_val = base["best_val_loss"]

    colors = ["#2f7d31" if d < 0 else "#b23b3b" for d in deltas]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1]})

    ax = axes[0]
    bars = ax.barh(names, deltas, color=colors, alpha=0.85)
    ax.axvline(0, color="black", lw=0.8)
    ax.invert_yaxis()
    lo, hi = min(deltas), max(deltas)
    ax.set_xlim(lo - 0.045, hi + 0.045)
    for b, d, r in zip(bars, deltas, variants):
        sign = "+" if d > 0 else "−"
        ax.text(d + (0.006 if d >= 0 else -0.006), b.get_y() + b.get_height() / 2,
                f"{sign}{abs(d):.3f}", va="center",
                ha="left" if d >= 0 else "right", fontsize=9)
    ax.set_xlabel("Δ val_loss（相对 baseline，负值更好）" if zh else "Δ val_loss vs baseline")
    ax.set_title("组件 → 收益（30M，5000 步）" if zh else "Component gain (30M, 5k steps)")
    ax.grid(axis="x", alpha=0.3)

    ax = axes[1]
    names_all = ["baseline"] + names
    vals_all = [base_val] + vals
    ppl_all = [base["ppl"]] + [r["ppl"] for r in variants]
    bars = ax.bar(names_all, vals_all, color=["#555555"] + ["#2f6db2"] * len(names), alpha=0.85)
    ax.set_ylim(base_val - 0.35, max(vals_all) + 0.1)
    for b, v, p in zip(bars, vals_all, ppl_all):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}\nPPL {p:.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("val_loss")
    ax.set_title("绝对验证损失" if zh else "Absolute val loss")
    ax.tick_params(axis="x", labelrotation=15)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle("30M 架构消融：每次只换一个组件，其余完全相同" if zh
                 else "30M architecture ablation (one component at a time)", fontsize=11)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(f"已保存 {out}")


if __name__ == "__main__":
    main()
