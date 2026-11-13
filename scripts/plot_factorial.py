"""fig8 预算实验：modern 的收益随训练 token 与规模的变化。

    python scripts/plot_factorial.py
输出 outputs/figures/fig8_factorial.png

面板 a：五个格子的配对 Δ（modern − baseline）对**绝对训练 token**（对数轴），
        含 124M 控制格（2,048 万 token、seq 512）——用来判断收益衰减跟绝对
        token 走还是跟 token/参数走（数据来自 outputs/budget_points.json）。
面板 b：两条 3.7 token/参数 run 的日志 Δ 随训练 token 的变化（同一网格内比较）。
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker as mticker
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"

for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(f).exists():
        matplotlib.font_manager.fontManager.addfont(f)
        ZH = matplotlib.font_manager.FontProperties(fname=f).get_name()
        break
else:
    ZH = "DejaVu Sans"

plt.rcParams.update({
    "font.family": ZH, "font.size": 7.5,
    "axes.labelsize": 8, "axes.titlesize": 8, "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "legend.fontsize": 7,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
BLUE, ORANGE, GRAY = "#3B6FB6", "#D4772B", "#8A8A8A"


def panel(ax, letter):
    ax.text(-0.16, 1.06, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="left")


def read_evals(run: str) -> dict[int, float]:
    p = ROOT / "outputs" / "logs" / run / "train.jsonl"
    out = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if "val_loss" in line:
            d = json.loads(line)
            out[d["step"]] = d["val_loss"]
    return out


def delta_curve(base: str, modern: str, tokens_per_step: int):
    b = read_evals(base)
    m = read_evals(modern)
    steps = sorted(set(b) & set(m))
    return ([s * tokens_per_step / 1e6 for s in steps],
            [m[s] - b[s] for s in steps])


def main() -> None:
    rows = json.loads((ROOT / "outputs" / "budget_points.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))

    ax = axes[0]
    for label, color in (("30M", BLUE), ("124M", ORANGE)):
        pts = sorted([r for r in rows if r["size"] == label], key=lambda r: r["tokens"])
        if not pts:
            continue
        xs = [r["tokens"] / 1e6 for r in pts]
        ys = [r["delta"] for r in pts]
        es = [1.96 * r["se"] for r in pts]
        ax.errorbar(xs, ys, yerr=es, marker="o", ms=4.5, lw=1.2, color=color,
                    capsize=2.5, elinewidth=0.9, label=label)
        for x, y, r in zip(xs, ys, pts):
            key = (label, round(r["tokens"] / 1e6))
            if key == ("124M", 20):
                continue
            off = {("30M", 20): (9, -12), ("30M", 111): (8, 5),
                   ("124M", 20): (8, -22), ("124M", 85): (8, 5),
                   ("124M", 464): (-9, 8)}.get(key, (8, 5))
            ax.annotate(f"{y:+.3f}", (x, y), textcoords="offset points",
                        xytext=off, fontsize=6.6, color=color,
                        ha="right" if off[0] < 0 else "left")
    ax.axhline(0, color=GRAY, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(mticker.NullLocator())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xticks([20, 50, 100, 200, 500])
    ax.set_xticklabels(["20", "50", "100", "200", "500"])
    ax.set_xlim(15, 700)
    ax.set_ylim(-0.135, 0.012)
    ax.set_xlabel("训练 token / 百万（对数轴）")
    ax.set_ylabel("Δ 验证损失（modern − baseline）")
    ax.legend(loc="lower right")
    panel(ax, "a")

    ax = axes[1]
    for label, base, modern, tps, color in (
            ("30M", "30m-tpp3.7-main", "30m-tpp3.7-modern", 4096, BLUE),
            ("124M", "124m-main", "124m-modern", 32768, ORANGE)):
        xs, ys = delta_curve(base, modern, tps)
        ax.plot(xs, ys, marker="o", ms=2.5, lw=1.2, color=color, label=label)
    ax.axhline(0, color=GRAY, lw=0.7, ls="--")
    ax.set_xlabel("训练 token / 百万")
    ax.set_ylabel("Δ 验证损失（日志，单网格）")
    ax.legend(loc="lower right")
    ax.set_ylim(-0.13, 0.01)
    panel(ax, "b")

    fig.tight_layout()
    out = FIG / "fig8_factorial.png"
    fig.savefig(out)
    print("已保存", out)


if __name__ == "__main__":
    main()