"""对 eval_adherence.py 写出的逐条结果做配对检验。

两个模型对同一个 case、同一个 seed 用的是同一段提示词与同一段随机数，
因此逐条命中结果可以配对：
  - McNemar 精确检验：只统计"一个模型命中、另一个没命中"的 discordant 对；
  - 配对 bootstrap：关键词召回率之差、生成长度之差的 95% CI。

    python scripts/analyze_adherence.py outputs/adherence.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def mcnemar(b: int, c: int) -> float:
    """双侧精确 McNemar（二项检验，p=0.5）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2.0 ** n
    return min(1.0, 2.0 * tail)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--boot", type=int, default=20000)
    args = ap.parse_args()
    data = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    labels = list(data["models"].keys())
    if len(labels) != 2:
        raise SystemExit("恰好需要两个模型的结果")
    a_lab, b_lab = labels
    A, B = data["models"][a_lab]["items"], data["models"][b_lab]["items"]
    key = lambda r: (r["case"], r["seed"])
    A = {key(r): r for r in A}
    B = {key(r): r for r in B}
    keys = sorted(set(A) & set(B))
    print(f"配对样本 {len(keys)} 条（{a_lab} vs {b_lab}）\n")

    rng = np.random.default_rng(0)
    for metric in ("all_hit", "fmt_ok"):
        b = sum(1 for k in keys if A[k][metric] and not B[k][metric])
        c = sum(1 for k in keys if B[k][metric] and not A[k][metric])
        pa = sum(A[k][metric] for k in keys) / len(keys)
        pb = sum(B[k][metric] for k in keys) / len(keys)
        print(f"{metric:<8} {a_lab} {pa:.1%}  vs  {b_lab} {pb:.1%}   "
              f"discordant b={b} c={c}   McNemar p={mcnemar(b, c):.3f}")

    # 每条样本的关键词命中比例
    ra = np.array([A[k]["kw_recall"] for k in keys])
    rb = np.array([B[k]["kw_recall"] for k in keys])
    d = rb - ra
    idx = rng.integers(0, len(d), size=(args.boot, len(d)))
    ci = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    print(f"\n关键词召回 {a_lab} {ra.mean():.1%} → {b_lab} {rb.mean():.1%}，"
          f"Δ={d.mean():+.1%}，95% CI [{ci[0]:+.1%}, {ci[1]:+.1%}]，"
          f"bootstrap P(Δ>0)={float((d[idx].mean(axis=1) > 0).mean()):.3f}")

    la = np.array([A[k]["length"] for k in keys], dtype=float)
    lb = np.array([B[k]["length"] for k in keys], dtype=float)
    dl = lb - la
    ci_l = np.percentile(dl[rng.integers(0, len(dl), size=(args.boot, len(dl)))].mean(axis=1),
                         [2.5, 97.5])
    print(f"生成长度   {a_lab} {la.mean():.1f} → {b_lab} {lb.mean():.1f}，"
          f"Δ={dl.mean():+.1f}，95% CI [{ci_l[0]:+.1f}, {ci_l[1]:+.1f}]")

    out = Path(args.json_path).with_name(Path(args.json_path).stem + "_stats.json")
    out.write_text(json.dumps({
        "pairs": len(keys),
        "mcnemar": {m: {"b": sum(1 for k in keys if A[k][m] and not B[k][m]),
                        "c": sum(1 for k in keys if B[k][m] and not A[k][m])}
                    for m in ("all_hit", "fmt_ok")},
        "kw_recall": {"a": float(ra.mean()), "b": float(rb.mean()),
                      "delta": float(d.mean()), "ci95": [float(ci[0]), float(ci[1])]},
        "length": {"a": float(la.mean()), "b": float(lb.mean()),
                   "delta": float(dl.mean()), "ci95": [float(ci_l[0]), float(ci_l[1])]},
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
