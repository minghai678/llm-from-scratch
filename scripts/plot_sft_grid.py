"""fig6：SFT 验证损失对评估网格相位的敏感性。

    python scripts/plot_sft_grid.py

数据来源：
  * 不同网格的均值来自 outputs/_tmp_phase.py（同一个 sft-124m-modern checkpoint）；
  * 逐窗口损失来自 outputs/sft_windows.npz（1,024 个均匀窗口，base/modern 各一份）。
输出：outputs/figures/fig6_sft_grid.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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
    "axes.labelsize": 8, "axes.titlesize": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "legend.frameon": False, "legend.fontsize": 7,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
ORANGE = "#D4772B"
GRAY = "#8A8A8A"

# (label, value) —— 同一个 modern checkpoint，只改窗口网格
GRIDS = [
    ("60 窗", 0.9657),
    ("60 窗\n+1,000", 1.0240),
    ("60 窗\n+108,000", 1.0302),
    ("120 窗", 1.0693),
    ("1,024 窗", 1.0585),
    ("1,024 窗\n+6,000", 1.0643),
]

d = np.load(ROOT / "outputs" / "sft_windows.npz")
base, modern = d["base_plain"], d["modern_plain"]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6))

xs = np.arange(len(GRIDS))
ys = [v for _, v in GRIDS]
a.plot(xs, ys, "o-", color=ORANGE, ms=4, lw=1.0, zorder=4)
for x, y in zip(xs, ys):
    if x == 0:
        a.annotate(f"{y:.3f}", (x, y), xytext=(9, -2), textcoords="offset points",
                   ha="left", fontsize=6.5, color=ORANGE)
        continue
    dy = -13 if abs(y - 1.0585) < 0.006 else 7
    a.annotate(f"{y:.3f}", (x, y), xytext=(0, dy), textcoords="offset points",
               ha="center", fontsize=6.5, color=ORANGE)
a.axhline(1.0585, color=GRAY, lw=0.7, ls="--")
a.text(0.02, 1.0585, "1,024 窗网格 = 1.0585", fontsize=6.2, color=GRAY, va="bottom", ha="left")
a.set_xticks(xs)
a.set_xticklabels([l for l, _ in GRIDS], fontsize=6.3)
a.set_ylim(0.93, 1.115)
a.set_ylabel("验证损失（同一模型）")
a.set_xlabel("评估窗口网格")
a.text(-0.13, 1.06, "a", transform=a.transAxes, fontsize=10, fontweight="bold",
       va="bottom", ha="left")

rng = np.random.default_rng(0)
idx = rng.integers(0, len(modern), size=(20000, 60))
means = modern[idx].mean(axis=1)
b.hist(means, bins=70, color=ORANGE, alpha=0.55, edgecolor="none", density=True,
       label="随机抽 60 窗（20,000 次）")
for v in (0.9657, 1.0240, 1.0302, 1.0693):
    b.axvline(v, color=GRAY, lw=0.7, ls=":")
b.set_ylim(0, 15)
b.annotate(f"随机抽样的 σ = {means.std():.3f}\n虚线：实际用过的四个网格",
           (0.955, 13.6), fontsize=6.3, color=GRAY, ha="left", va="top")
b.set_xlabel("60 个窗口的均值")
b.set_ylabel("密度")
b.set_xlim(0.94, 1.115)
b.text(-0.16, 1.06, "b", transform=b.transAxes, fontsize=10, fontweight="bold",
       va="bottom", ha="left")

fig.savefig(FIG / "fig6_sft_grid.png")
print("wrote", FIG / "fig6_sft_grid.png",
      "| random-60 sd =", round(float(means.std()), 4),
      "| observed grid range =", round(1.0693 - 0.9657, 4))
