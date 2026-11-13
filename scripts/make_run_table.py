"""汇总 models/*/summary.json，生成报告附录用的运行清单表。

    python scripts/make_run_table.py   # -> outputs/run_table.md
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GROUPS = [
    ("预训练", lambda n: n in ("124m-main", "124m-modern")),
    ("早期探索", lambda n: n in ("30m-2k", "30m-bs8x1-seq512")),
    ("30M 消融", lambda n: n.startswith("ablate-")),
    ("SFT", lambda n: n.startswith("sft-")),
    ("2×2 因子", lambda n: "-tpp" in n),
    ("控制格", lambda n: "ctrl" in n or "control" in n),
]


def purpose(name: str, cfg: dict) -> str:
    if name == "124m-main":
        return "主线基线"
    if name == "124m-modern":
        return "同配置补跑"
    if name == "30m-2k":
        return "2,000 步的预算探针"
    if name == "30m-bs8x1-seq512":
        return "小 batch 对照"
    if name.startswith("ablate-"):
        return "消融 " + name.replace("ablate-", "")
    if name.startswith("sft-"):
        return "SFT（2,000 步）"
    if "-tpp" in name:
        return "2×2：" + name.split("-tpp")[1]
    if "ctrl" in name:
        return "控制格（同 token、同 seq）"
    return ""


def main() -> None:
    runs = []
    for d in sorted((ROOT / "models").iterdir()):
        f = d / "summary.json"
        if not f.exists():
            continue
        s = json.loads(f.read_text(encoding="utf-8"))
        cfg = s.get("config", {})
        runs.append({
            "name": d.name, "params": s["params"], "steps": s["steps"],
            "tokens": s["total_tokens"], "val": s["best_val_loss"],
            "minutes": s.get("minutes", 0.0), "cfg": cfg,
        })
    order = {g: i for i, (g, _) in enumerate(GROUPS)}
    def group_of(n):
        for g, test in GROUPS:
            if test(n):
                return g
        return "其他"
    runs.sort(key=lambda r: (order.get(group_of(r["name"]), 99), r["name"]))

    lines = ["| 运行 | 参数量 | 步数 | 训练 token | 验证损失 | 墙钟 | 用途 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in runs:
        mins = r["minutes"]
        wall = f"{mins/60:.1f} h" if mins >= 90 else ("<1 min" if mins < 1 else f"{mins:.0f} min")
        lines.append(f"| `{r['name']}` | {r['params']/1e6:.2f}M | {r['steps']:,} | "
                     f"{r['tokens']/1e6:.1f}M | {r['val']:.4f} | {wall} | {purpose(r['name'], r['cfg'])} |")
    total_h = sum(r["minutes"] for r in runs) / 60
    lines.append("")
    lines.append(f"{len(runs)} 个 run，累计 {total_h:.1f} GPU·小时（只计成功跑完的训练，不含评估与调试）。")
    out = ROOT / "outputs" / "run_table.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
