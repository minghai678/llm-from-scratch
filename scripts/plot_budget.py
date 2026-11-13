"""把四格 2×2 与控制格放到两条横轴上：绝对值 token 数与 token/参数。

用途：判断架构收益的衰减到底跟"每个参数分到多少 token"走，还是跟
"总共见过多少 token"走。控制格（124M、2,048 万 token、seq 512）补齐了
最后一个点：它与 30M@0.68 同绝对 token、同序列长度、同步数，只变规模。

    python scripts/plot_budget.py   # -> outputs/budget_points.json, fig9_budget.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
font_manager.fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False

# (规模, 训练 token, 参数量, 配对结果文件)
CELLS = [
    ("30M", 20.48e6, 30.14e6, "outputs/paired_ablation.json"),
    ("30M", 110.592e6, 30.14e6, "outputs/paired_factorial_30m.json"),
    ("124M", 85.1968e6, 124.44e6, "outputs/paired_factorial_124m.json"),
    ("124M", 463.798272e6, 124.44e6, "outputs/paired_124m.json"),
    ("124M", 20.48e6, 124.44e6, "outputs/paired_ctrl20m.json"),
]


def delta(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    best = None
    for c in data["comparisons"]:
        a, b = c["a"].lower(), c["b"].lower()
        if "modern" in a and "modern" not in b:
            d, se = c["delta"], c["se"]      # delta = mean(a) - mean(b)
        elif "modern" in b and "modern" not in a:
            d, se = -c["delta"], c["se"]
        else:
            continue
        best = (d, se)
    if best is None:
        raise SystemExit(f"{path} 里找不到 modern 对比")
    return best


def main() -> None:
    rows = []
    for size, tokens, params, rel in CELLS:
        p = ROOT / rel
        if not p.exists():
            print(f"[跳过] {rel}")
            continue
        d, se = delta(p)
        rows.append({"size": size, "tokens": tokens, "params": params, "tpp": tokens / params,
                     "delta": d, "se": se, "src": rel})
        print(f"{size:>4} {tokens/1e6:7.1f}M tok  {tokens/params:5.2f} tok/param  "
              f"Δ={d:+.4f} ± {1.96*se:.4f}")
    out = ROOT / "outputs" / "budget_points.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    colors = {"30M": "#2b6cb0", "124M": "#c05621"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, key, xlabel in ((axes[0], "tokens", "训练 token 数（百万，对数轴）"),
                            (axes[1], "tpp", "训练预算 / token 每参数")):
        for size in ("30M", "124M"):
            pts = sorted([r for r in rows if r["size"] == size], key=lambda r: r[key])
            if not pts:
                continue
            x = [r[key] / (1e6 if key == "tokens" else 1) for r in pts]
            y = [r["delta"] for r in pts]
            e = [1.96 * r["se"] for r in pts]
            ax.errorbar(x, y, yerr=e, marker="o", ms=5, lw=1.4, capsize=2,
                        color=colors[size], label=size)
            for xi, yi, r in zip(x, y, pts):
                ax.annotate(f"{yi:+.3f}", (xi, yi), textcoords="offset points",
                            xytext=(4, 5), fontsize=7.5, color=colors[size])
        ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Δ 验证损失（modern − 基线）")
        if key == "tokens":
            ax.set_xscale("log")
            ax.set_xticks([20, 50, 100, 200, 500])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        else:
            ax.set_xticks([0.165, 0.68, 3.7])
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            ax.minorticks_off()
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "outputs" / "figures" / "fig9_budget.png", dpi=200)
    print("已写入 outputs/figures/fig9_budget.png")


if __name__ == "__main__":
    main()
