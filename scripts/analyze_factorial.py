"""2x2 因子实验：把「模型规模」与「token/参数比」解耦。

四格（每格 Δ = modern − baseline，来自 eval_paired.py 的逐 batch 配对重测）：
    (30M,  0.68 tok/param) 30M 消融，5,000 步 / 20.48M token
    (30M,  3.7  tok/param) 30M 长跑，27,000 步 / 110.6M token
    (124M, 0.68 tok/param) 124M 短跑，2,600 步 / 85.2M token
    (124M, 3.7  tok/param) 124M 主跑，14,154 步 / 463.8M token

交互项 = (Δ30@3.7 − Δ30@0.68) − (Δ124@3.7 − Δ124@0.68)：
负值说明「预算加长时，30M 的 modern 收益改善得比 124M 多」。

    python scripts/analyze_factorial.py     # -> outputs/factorial.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.exists():
        print(f"[缺少] {rel}")
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def delta_from_paired(d: dict, ref: str, other: str) -> tuple[float, float]:
    """返回 (Δ = other − ref, SE)。比较项里 delta = mean(a) − mean(b)。"""
    for c in d["comparisons"]:
        if {c.get("a"), c.get("b")} == {ref, other}:
            sign = 1.0 if c["a"] == other else -1.0
            return sign * c["delta"], c["se"]
    raise KeyError(f"{ref} vs {other} 不在 paired json 里")


def mean_loss(d: dict, label: str) -> float:
    losses = d["results"][label]["losses"]
    return sum(losses) / len(losses)


def main() -> None:
    cells: dict[str, dict] = {}
    specs = [
        ("30M@0.68", "outputs/paired_ablation.json", "baseline", "modern"),
        ("30M@3.7", "outputs/paired_factorial_30m.json", "baseline", "modern"),
        ("124M@0.68", "outputs/paired_factorial_124m.json", "baseline", "modern"),
        ("124M@3.7", "outputs/paired_124m.json", "基线", "modern"),
    ]
    for name, rel, ref, other in specs:
        d = load(rel)
        if d is None:
            continue
        try:
            delta, se = delta_from_paired(d, ref, other)
        except KeyError as e:
            print(f"[跳过] {name}: {e}")
            continue
        base = mean_loss(d, ref)
        cells[name] = {"delta": delta, "se": se, "base": base,
                       "rel": delta / base,
                       "ci95": [delta - 1.96 * se, delta + 1.96 * se]}

    print(f"{'格子':<12}{'baseline':>10}{'Δ (nats)':>11}{'SE':>8}{'相对':>9}")
    print("-" * 52)
    for name, c in cells.items():
        print(f"{name:<12}{c['base']:>10.4f}{c['delta']:>+11.4f}{c['se']:>8.4f}{c['rel']:>+9.2%}")

    need = ["30M@0.68", "30M@3.7", "124M@0.68", "124M@3.7"]
    out: dict = {"cells": cells}
    if all(k in cells for k in need):
        inter = (cells["30M@3.7"]["delta"] - cells["30M@0.68"]["delta"]
                 - cells["124M@3.7"]["delta"] + cells["124M@0.68"]["delta"])
        se = math.sqrt(sum(cells[k]["se"] ** 2 for k in need))
        z = inter / se if se else 0.0
        print(f"\n交互项 = {inter:+.4f} nats，SE {se:.4f}，z = {z:+.2f}")
        out["interaction"] = {"delta": inter, "se": se, "z": z}

    p = ROOT / "outputs" / "factorial.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {p}")


if __name__ == "__main__":
    main()
