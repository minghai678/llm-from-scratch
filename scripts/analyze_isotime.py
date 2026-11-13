"""等墙钟 / 等 token 对照：两个 124M run 放在同一条时间轴上比较。

train.jsonl 没有时间戳，只记了每个区间的吞吐 tok_s，可以对区间积分重建墙钟：
    第 i 行覆盖 (step_i - step_{i-1}) 步，tokens = 步数 x tokens_per_step
    区间耗时 = tokens / tok_s
首个 step 0 的行覆盖 1 步；eval 的耗时会被算进它后面的那个区间，
所以积分结果应当接近 summary.json 里的 minutes（脚本会打印两者对比）。

回答的问题：架构改动让每 token 变便宜还是变贵？"多等 172 分钟"买到的是
同样的 token，因此等 token 与等墙钟的结论会不一样。

    python scripts/analyze_isotime.py
输出 outputs/isotime.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "outputs" / "logs"
RUNS = ["124m-main", "124m-modern"]


def load(run: str) -> dict:
    summary = json.loads((ROOT / "models" / run / "summary.json").read_text(encoding="utf-8"))
    tps = summary["tokens_per_step"]
    t = 0.0
    prev_step = -1
    times: list[float] = []
    vals: list[float] = []
    val_steps: list[int] = []
    for line in (LOG / run / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "val_loss" in r:
            times.append(t / 60.0)          # 该步训练结束、eval 之前
            vals.append(r["val_loss"])
            val_steps.append(r["step"])
            continue
        steps = r["step"] - prev_step
        t += steps * tps / r["tok_s"]
        prev_step = r["step"]
    return {
        "run": run,
        "params": summary["params"],
        "steps": summary["steps"],
        "tokens": summary["total_tokens"],
        "minutes": summary["minutes"],
        "minutes_integrated": t / 60.0,
        "time": np.asarray(times),
        "val": np.asarray(vals),
        "val_step": np.asarray(val_steps),
    }


def at_time(d: dict, minutes: float) -> float:
    return float(np.interp(minutes, d["time"], d["val"]))


def at_tokens(d: dict, tokens: float) -> float:
    secs = (tokens / d["tokens"]) * d["minutes"] * 60.0      # 近似：按平均吞吐换算
    return at_time(d, secs / 60.0)


def main() -> None:
    d = {run: load(run) for run in RUNS}
    print(f"{'run':<14} {'steps':>7} {'tokens':>13} {'积分分钟':>9} {'summary':>8} "
          f"{'平均 tok/s':>10} {'有效 TFLOP/s':>12}")
    print("-" * 80)
    for run, x in d.items():
        secs = x["minutes"] * 60.0
        tflops = 6.0 * x["params"] * x["tokens"] / secs / 1e12
        print(f"{run:<14} {x['steps']:>7} {x['tokens']:>13,} {x['minutes_integrated']:>9.1f} "
              f"{x['minutes']:>8.1f} {x['tokens'] / secs:>10.0f} {tflops:>12.2f}")

    base, mod = d["124m-main"], d["124m-modern"]
    print("\n等墙钟（GPU 分钟）：")
    print(f"{'分钟':>7} {'基线 val':>10} {'modern val':>11} {'Δ':>9}")
    for m in (60, 120, 180, 240, 300, 360, 406.3):
        b, mo = at_time(base, m), at_time(mod, m)
        print(f"{m:>7.1f} {b:>10.4f} {mo:>11.4f} {mo - b:>+9.4f}")

    print("\n等 token：")
    print(f"{'tokens':>13} {'基线 val':>10} {'modern val':>11} {'Δ':>9}")
    for tk in (50e6, 100e6, 200e6, 300e6, 400e6, 463.8e6):
        b, mo = at_tokens(base, tk), at_tokens(mod, tk)
        print(f"{tk / 1e6:>10.0f}M {b:>10.4f} {mo:>11.4f} {mo - b:>+9.4f}")

    t_eq = base["minutes"]
    mod_val_at_t = at_time(mod, t_eq)
    mod_step = float(np.interp(t_eq, mod["time"], mod["val_step"]))
    mod_tok = mod_step * 32768
    print(f"\n基线跑到终点时用了 {t_eq:.1f} 分钟（{base['tokens']:,} token，val {base['val'][-1]:.5f}）。")
    print(f"同样的 {t_eq:.1f} 分钟，modern 只跑到约 {mod_step:.0f} 步 / {mod_tok / 1e6:.0f}M token，"
          f"val {mod_val_at_t:.5f}（Δ {mod_val_at_t - base['val'][-1]:+.4f}）。")
    print(f"modern 跑完全程 {mod['minutes']:.1f} 分钟，比基线多 {mod['minutes'] - base['minutes']:.1f} 分钟"
          f"（{mod['minutes'] / base['minutes']:.2f}x）。")

    out = {
        "runs": {run: {k: v for k, v in x.items() if k not in ("time", "val", "val_step")}
                 | {"val_at_minutes": {str(m): at_time(x, m) for m in (60, 120, 180, 240, 300, 360)},
                    "val_at_tokens": {str(int(tk)): at_tokens(x, tk)
                                      for tk in (50e6, 100e6, 200e6, 300e6, 400e6)}}
                 for run, x in d.items()},
        "equal_time_406min": {"baseline_val": float(base["val"][-1]),
                              "modern_val": mod_val_at_t,
                              "modern_step": mod_step,
                              "modern_tokens": float(mod_tok)},
        "speed_ratio": mod["minutes"] / base["minutes"],
    }
    path = ROOT / "outputs" / "isotime.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {path}")


if __name__ == "__main__":
    main()
