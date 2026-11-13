"""汇总 30M 消融的多个 seed：均值 ± 标准差，以及按 seed 配对的 Δ。

同一 seed 下五个变体共享初始化与数据顺序（common random numbers），
所以 Δ_variant = val_variant - val_baseline 可以按 seed 配对，标准差直接用
seed 之间的离散度，比单次跑出来的一个小数点可靠得多。

    python scripts/aggregate_seeds.py
读 outputs/ablation.json, outputs/ablation-s1.json, outputs/ablation-s2.json
写 outputs/ablation_seeds.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FILES = ["outputs/ablation.json", "outputs/ablation-s1.json", "outputs/ablation-s2.json"]


def main() -> None:
    runs = []
    for rel in FILES:
        p = ROOT / rel
        if not p.exists():
            print(f"[跳过] 缺少 {rel}")
            continue
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    if len(runs) < 2:
        raise SystemExit("至少需要两个 seed 的结果")

    names = [r["variant"] for r in runs[0]["results"]]
    table: dict[str, list[float]] = {n: [] for n in names}
    for run in runs:
        for row in run["results"]:
            table[row["variant"]].append(row["best_val_loss"])

    print(f"{len(runs)} 个 seed：{[r['seed'] for r in runs]}\n")
    print(f"{'变体':<10} {'均值':>8} {'标准差':>8} {'Δ vs 基线':>10} {'每 seed 的 Δ':>26}")
    print("-" * 70)
    base = np.asarray(table["baseline"])
    out = {}
    for n in names:
        v = np.asarray(table[n])
        d = v - base
        out[n] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "delta_mean": float(d.mean()), "delta_std": float(d.std(ddof=1)) if len(v) > 1 else 0.0,
                  "delta_by_seed": [round(float(x), 5) for x in d]}
        print(f"{n:<10} {v.mean():8.4f} {out[n]['std']:8.4f} {d.mean():+10.4f} "
              f"{'  '.join(f'{x:+.4f}' for x in d):>26}")

    p = ROOT / "outputs" / "ablation_seeds.json"
    p.write_text(json.dumps({"seeds": [r["seed"] for r in runs], "results": out},
                            ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {p}")


if __name__ == "__main__":
    main()
