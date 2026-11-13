"""逐设置比较两份 SFT 权重：关键词命中用 McNemar，d2/长度用配对均值差。

    python scripts/analyze_decoding.py   # 读 outputs/decoding.json，写 outputs/decoding_pairs.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A, B = "基线 + SFT", "modern + SFT"


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main() -> None:
    d = json.loads((ROOT / "outputs" / "decoding.json").read_text(encoding="utf-8"))
    settings = d["settings"]
    rows = []
    for s in settings:
        ra, rb = d["models"][A][s], d["models"][B][s]
        hits_a = [h for it in ra["items"] for h in it["hits"]]
        hits_b = [h for it in rb["items"] for h in it["hits"]]
        n = len(hits_a)
        b = sum(1 for x, y in zip(hits_a, hits_b) if x and not y)   # 基线中、modern 未中
        c = sum(1 for x, y in zip(hits_a, hits_b) if y and not x)
        p = mcnemar_exact(b, c)
        # all_hit 的配对
        ah_a = [it["all_hit"] for it in ra["items"]]
        ah_b = [it["all_hit"] for it in rb["items"]]
        ab = sum(1 for x, y in zip(ah_a, ah_b) if x and not y)
        ac = sum(1 for x, y in zip(ah_a, ah_b) if y and not x)
        pa = mcnemar_exact(ab, ac)
        da = [it["d2"] for it in ra["items"]]
        db = [it["d2"] for it in rb["items"]]
        diff = [y - x for x, y in zip(da, db)]
        md = sum(diff) / len(diff)
        sd = math.sqrt(sum((v - md) ** 2 for v in diff) / (len(diff) - 1))
        rows.append({
            "setting": s,
            "kw_a": sum(hits_a), "kw_b": sum(hits_b), "kw_n": n,
            "kw_delta_pp": 100 * (sum(hits_b) - sum(hits_a)) / n,
            "b": b, "c": c, "p_kw": p,
            "all_a": sum(ah_a), "all_b": sum(ah_b), "p_all": pa,
            "d2_a": sum(da) / len(da), "d2_b": sum(db) / len(db),
            "d2_delta": md, "d2_se": sd / math.sqrt(len(diff)),
        })
        print(f"{s:>18} | {sum(hits_a):>3}/{n} {sum(hits_b):>3}/{n} | "
              f"{rows[-1]['kw_delta_pp']:+5.1f}pp b={b} c={c} p={p:.3f} | "
              f"all {sum(ah_a):>2} {sum(ah_b):>2} p={pa:.3f} | "
              f"d2 {rows[-1]['d2_a']:.3f}->{rows[-1]['d2_b']:.3f} ({md:+.3f})")
    out = ROOT / "outputs" / "decoding_pairs.json"
    out.write_text(json.dumps({"models": [A, B], "rows": rows}, ensure_ascii=False, indent=2),
                   encoding="utf-8")
    print("已写入", out)


if __name__ == "__main__":
    main()
