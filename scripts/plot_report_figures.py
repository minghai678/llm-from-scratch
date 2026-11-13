"""生成正文报告用的三组图（Nature 风格：无图内标题、细线、面板字母）。

    python scripts/plot_report_figures.py

输出：
    outputs/figures/fig1_pretrain.png   124M 预训练收敛与 modern 差距
    outputs/figures/fig2_ablation.png   30M 消融：收益与收敛轨迹
    outputs/figures/fig3_sft.png        SFT 验证曲线与指令遵循
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "logs"
FIG = ROOT / "outputs" / "figures"

# ---- 全局样式 -------------------------------------------------------------
for f in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
    if Path(f).exists():
        matplotlib.font_manager.fontManager.addfont(f)
        ZH = matplotlib.font_manager.FontProperties(fname=f).get_name()
        break
else:  # pragma: no cover
    ZH = "DejaVu Sans"

plt.rcParams.update({
    "font.family": ZH,
    "font.size": 7.5,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.frameon": False,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "axes.unicode_minus": False,
})

BLUE = "#1f6fb2"
ORANGE = "#d55e00"
GREEN = "#2a9d5c"
PURPLE = "#7b52ab"
GRAY = "#5f5f5f"
LIGHT = "#9ec5e8"


def rows(run: str) -> list[dict]:
    with open(LOG / run / "train.jsonl", encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def smooth(vals: list[float], k: int) -> list[float]:
    out, acc = [], 0.0
    for i, v in enumerate(vals):
        acc += v
        if i >= k:
            acc -= vals[i - k]
        out.append(acc / min(i + 1, k))
    return out


def kw_pooled(path: Path, label: str) -> float:
    """按 230 个关键词机会汇总召回率（80 次生成）。"""
    items = json.loads(path.read_text(encoding="utf-8"))["models"][label]["items"]
    hit = sum(sum(i["hits"]) for i in items)
    tot = sum(len(i["keys"]) for i in items)
    return 100.0 * hit / tot


def panel(ax, letter: str) -> None:
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom")


def save(fig, name: str) -> None:
    fig.savefig(FIG / name, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"已保存 {FIG / name}")


# ---- 图 1：预训练收敛 + modern 差距 --------------------------------------
def fig1() -> None:
    base = rows("124m-main")
    modern = rows("124m-modern")

    tr = [(r["step"] * 32768 / 1e6, r["loss"]) for r in base if "loss" in r]
    va = [(r["step"] * 32768 / 1e6, r["val_loss"]) for r in base if "val_loss" in r]
    mv = {r["step"]: r["val_loss"] for r in modern if "val_loss" in r}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.72),
                                   gridspec_kw={"width_ratios": [1.45, 1]})

    ax1.plot([x for x, _ in tr], [y for _, y in tr], color=LIGHT, lw=0.5, alpha=0.75,
             label="训练损失（原始）")
    ax1.plot([x for x, _ in tr], smooth([y for _, y in tr], 60), color=BLUE, lw=1.3,
             label="训练损失（滑动平均）")
    ax1.plot([x for x, _ in va], [y for _, y in va], color=ORANGE, lw=1.2,
             marker="o", ms=2.2, label="验证损失")
    ax1.annotate("首步 10.88\n（理论 10.82）", xy=(0.05, 10.88), xytext=(55, 9.3),
                 fontsize=6.5, color=GRAY,
                 arrowprops=dict(arrowstyle="-", lw=0.5, color=GRAY))
    ax1.annotate("1.282", xy=(va[-1][0], va[-1][1]), xytext=(6, 5),
                 textcoords="offset points", fontsize=7, color=ORANGE)
    ax1.set_xlabel("训练 token 数（百万）")
    ax1.set_ylabel("损失（nats/token）")
    ax1.set_xlim(-8, 490)
    ax1.set_ylim(1.1, 11.6)
    ax1.legend(loc="upper right", handlelength=1.4)
    ax1.grid(axis="y", color="0.9", lw=0.5)
    panel(ax1, "a")

    steps = sorted(mv)
    gaps = [mv[s] - dict(zip([r["step"] for r in base if "val_loss" in r],
                             [r["val_loss"] for r in base if "val_loss" in r]))[s] for s in steps]
    xs = [s * 32768 / 1e6 for s in steps]
    ax2.axhline(0, color="0.35", lw=0.6)
    ax2.plot(xs, gaps, color=GREEN, lw=1.2, marker="o", ms=2.4)
    ax2.annotate("−0.100", xy=(xs[0], gaps[0]), xytext=(4, -9),
                 textcoords="offset points", fontsize=7, color=GREEN)
    ax2.annotate("−0.008", xy=(xs[-1], gaps[-1]), xytext=(-30, -11),
                 textcoords="offset points", fontsize=7, color=GREEN)
    ax2.set_xlabel("训练 token 数（百万）")
    ax2.set_ylabel("验证损失差（modern − baseline）")
    ax2.set_xlim(-8, 490)
    ax2.set_ylim(-0.115, 0.012)
    ax2.grid(axis="y", color="0.9", lw=0.5)
    panel(ax2, "b")

    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig1_pretrain.png")


# ---- 图 2：30M 消融 -------------------------------------------------------
def fig2() -> None:
    runs = {
        "baseline": ("ablate-baseline", GRAY),
        "RoPE": ("ablate-rope", BLUE),
        "RMSNorm": ("ablate-rmsnorm", ORANGE),
        "SwiGLU": ("ablate-swiglu", PURPLE),
        "modern": ("ablate-modern", GREEN),
    }
    # 面板 a 用 256 个 batch 的配对重测均值（见 outputs/paired_ablation.json），
    # 不用单次 20 窗评估的 best_val_loss：后者含网格相位噪声。
    paired = json.loads((ROOT / "outputs" / "paired_ablation.json").read_text(encoding="utf-8"))["results"]
    base_val = paired["baseline"]["mean"]
    delta = {k: v["mean"] - base_val for k, v in paired.items() if k != "baseline"}
    order = ["rope", "rmsnorm", "swiglu", "modern"]
    labels = {"rope": "RoPE", "rmsnorm": "RMSNorm", "swiglu": "SwiGLU", "modern": "modern"}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.72),
                                   gridspec_kw={"width_ratios": [0.95, 1.35]})

    ys = list(range(len(order)))[::-1]
    vals = [delta[k] for k in order]
    colors = [GREEN if v < 0 else "#c0392b" for v in vals]
    ax1.barh(ys, vals, height=0.58, color=colors, alpha=0.9)
    ax1.axvline(0, color="0.3", lw=0.6)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([labels[k] for k in order])
    for y, v in zip(ys, vals):
        ax1.text(v + (0.004 if v >= 0 else -0.004), y,
                 f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=7)
    ax1.set_xlim(-0.145, 0.09)
    ax1.set_xlabel("Δ 验证损失（相对 baseline；负值更好）")
    ax1.grid(axis="x", color="0.9", lw=0.5)
    panel(ax1, "a")

    for name, (run, color) in runs.items():
        va = [(r["step"] * 4096 / 1e6, r["val_loss"]) for r in rows(run) if "val_loss" in r]
        ax2.plot([x for x, _ in va], [y for _, y in va], color=color, lw=1.1,
                 marker="o", ms=2.2, label=name)
    ax2.set_xlabel("训练 token 数（百万）")
    ax2.set_ylabel("验证损失")
    ax2.set_xlim(-0.6, 21.6)
    ax2.legend(loc="upper right", ncol=2, handlelength=1.3, columnspacing=0.9)
    ax2.grid(axis="y", color="0.9", lw=0.5)
    panel(ax2, "b")

    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig2_ablation.png")


# ---- 图 3：SFT ------------------------------------------------------------
def fig3() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.6),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    for run, color, label, tps in (
        ("sft-124m", BLUE, "baseline + SFT", 32768),
        ("sft-124m-modern", GREEN, "modern + SFT", 33792),
    ):
        va = [(r["step"] * tps / 1e6, r["val_loss"]) for r in rows(run) if "val_loss" in r]
        ax1.plot([x for x, _ in va], [y for _, y in va], color=color, lw=1.2,
                 marker="o", ms=2.2, label=label)
        ax1.annotate(f"{va[-1][1]:.3f}", xy=(va[-1][0], va[-1][1]), xytext=(4, 4),
                     textcoords="offset points", fontsize=7, color=color)
    ax1.set_xlabel("SFT 训练 token 数（百万）")
    ax1.set_ylabel("验证损失（仅回答部分）")
    ax1.set_xlim(-2, 72)
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax1.legend(loc="upper right")
    ax1.grid(axis="y", color="0.9", lw=0.5)
    panel(ax1, "a")

    names = ["预训练\n基线", "baseline\n+ SFT", "modern\n+ SFT"]
    vals = [kw_pooled(ROOT / "outputs" / "adherence_pretrain.json", "预训练基线"),
            kw_pooled(ROOT / "outputs" / "adherence.json", "基线+SFT"),
            kw_pooled(ROOT / "outputs" / "adherence.json", "modern+SFT")]
    cols = [GRAY, BLUE, GREEN]
    bars = ax2.bar(range(3), vals, width=0.58, color=cols, alpha=0.9)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%",
                 ha="center", fontsize=7.5)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(names, fontsize=6.8, linespacing=1.05)
    ax2.set_ylabel("关键词召回率（%）")
    ax2.set_ylim(0, 103)
    ax2.grid(axis="y", color="0.9", lw=0.5)
    panel(ax2, "b")

    fig.subplots_adjust(wspace=0.34)
    save(fig, "fig3_sft.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    fig1()
    fig2()
    fig3()
