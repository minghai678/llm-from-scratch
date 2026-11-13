"""绘制模型结构示意图（单栏宽度，Nature 风格细线框图）。

    python scripts/plot_architecture.py
    -> outputs/figures/fig0_architecture.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "figures" / "fig0_architecture.png"

for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(f).exists():
        matplotlib.font_manager.fontManager.addfont(f)
        ZH = matplotlib.font_manager.FontProperties(fname=f).get_name()
        break
else:  # pragma: no cover
    ZH = "DejaVu Sans"

plt.rcParams.update({
    "font.family": ZH,
    "font.size": 7,
    "axes.unicode_minus": False,
    "figure.dpi": 300,
})

BLUE_FILL = "#eaf2fa"
GRAY_FILL = "#f3f3f3"
EDGE = "#3d3d3d"


def box(ax, x0, y0, w, h, text, fc=BLUE_FILL, fs=6.6, lw=0.65):
    p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.35,rounding_size=0.8",
                       fc=fc, ec=EDGE, lw=lw)
    ax.add_patch(p)
    ax.text(x0 + w / 2, y0 + h / 2, text, ha="center", va="center",
            fontsize=fs, linespacing=1.25)
    return (x0, y0, w, h)


def arrow(ax, p0, p1, style="-|>", ls="-", color=EDGE, lw=0.65):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=6,
                                 lw=lw, color=color, linestyle=ls,
                                 shrinkA=1.5, shrinkB=1.5))


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.0, 2.15))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 32)
    ax.axis("off")

    # ---------- 主干 ----------
    y0, h = 22.5, 7.2
    b_emb = box(ax, 2, y0, 17, h, "Token embedding\n50,257 × 768")
    b_pos = box(ax, 22, y0, 11, h, "＋ 位置编码\nlearned, 1,024")
    b_blk = box(ax, 36, y0, 13, h, "12 × Transformer\nblock")
    b_ln = box(ax, 52, y0, 8.5, h, "LayerNorm")
    b_head = box(ax, 63.5, y0, 14.5, h, "Linear（与嵌入\n权重共享）")
    b_out = box(ax, 81, y0, 13, h, "Softmax\n下一 token")

    for a, b in ((b_emb, b_pos), (b_pos, b_blk), (b_blk, b_ln), (b_ln, b_head), (b_head, b_out)):
        arrow(ax, (a[0] + a[2], a[1] + a[3] / 2), (b[0], b[1] + b[3] / 2))

    # ---------- 展开 block ----------
    dy, dh = 6.6, 8.0
    ax.add_patch(FancyBboxPatch((34.5, 5.2), 64.8, 11.0,
                                boxstyle="round,pad=0.3,rounding_size=0.8",
                                fc="white", ec="#b0b0b0", lw=0.55, ls=(0, (3, 2))))

    b_ln1 = box(ax, 36, dy, 7, dh, "LayerNorm", fc=GRAY_FILL)
    b_attn = box(ax, 46, dy, 15, dh, "Causal self-attention\n12 heads × 64", fc=GRAY_FILL)
    b_add1 = box(ax, 64, dy + 2.1, 3, 3.8, "＋", fc="white", fs=8)
    b_ln2 = box(ax, 70, dy, 7, dh, "LayerNorm", fc=GRAY_FILL)
    b_mlp = box(ax, 80, dy, 12, dh, "MLP\n768→3,072\n→768, GELU", fc=GRAY_FILL, fs=6.0)
    b_add2 = box(ax, 95, dy + 2.1, 3, 3.8, "＋", fc="white", fs=8)

    for a, b in ((b_ln1, b_attn), (b_attn, b_add1), (b_add1, b_ln2), (b_ln2, b_mlp), (b_mlp, b_add2)):
        arrow(ax, (a[0] + a[2], a[1] + a[3] / 2), (b[0], b[1] + b[3] / 2))

    # 展开连线
    arrow(ax, (37.5, y0 - 0.2), (37.5, 16.4), ls=(0, (2, 2)), lw=0.55)

    ax.text(50, 1.2,
            "每个子层：x ← x + Sublayer(LN(x))；dropout = 0，bias = True；残差投影按 1/√(2L) 缩放初始化",
            ha="center", va="center", fontsize=6.0, color="#444444")

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    fig.savefig(OUT, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"已保存 {OUT}")


if __name__ == "__main__":
    main()
