"""架构消融：数据、步数、种子都一样，只换一个组件，对比验证集 loss。

5 个 30M 变体（每个 5000 步 = 20.5M tokens，约 8~9 分钟）：

    baseline   可学习位置编码 + LayerNorm + GELU 前馈 + 词嵌入共享
    rope       只换位置编码（旋转位置编码）
    rmsnorm    只换归一化（RMSNorm，去掉均值中心化和 bias）
    swiglu     只换前馈（SwiGLU 门控，隐层 8/3 倍，参数量持平）
    modern     三者都换（仍共享词嵌入）

用 30M 而不是 124M 跑，是因为单个变体只要几分钟，适合做「组件 → 收益」的对照表；
短跑只能看趋势，绝对值会比 124M 全量训练差。

    python scripts/ablate.py                 # 全部 5 个
    python scripts/ablate.py --only rope     # 只跑一个
    python scripts/ablate.py --max-iters 8000 --device cuda
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

VARIANTS: list[tuple[str, list[str]]] = [
    ("baseline", []),
    ("rope", ["--pos-emb", "rope"]),
    ("rmsnorm", ["--norm", "rmsnorm"]),
    ("swiglu", ["--mlp", "swiglu"]),
    ("modern", ["--pos-emb", "rope", "--norm", "rmsnorm", "--mlp", "swiglu"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description="30M 架构消融")
    ap.add_argument("--max-iters", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--eval-interval", type=int, default=1000)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    ap.add_argument("--only", default="", help="只跑某个变体名")
    ap.add_argument("--force", action="store_true", help="已有结果也重跑")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--suffix", default="", help="run 名后缀；seed≠1337 时默认自动加 -s<seed>")
    ap.add_argument("--out", default="", help="默认 outputs/ablation<suffix>.json")
    args = ap.parse_args()

    tag = args.suffix or ("" if args.seed == 1337 else f"-s{args.seed}")
    out = Path(args.out or f"outputs/ablation{tag}.json")
    rows: list[dict] = []
    for name, extra in VARIANTS:
        if args.only and name != args.only:
            continue
        run = f"ablate-{name}{tag}"
        summary = Path("models") / run / "summary.json"
        if summary.exists() and not args.force:
            print(f"[skip] {name} 已有结果：{summary}")
        else:
            cmd = [
                sys.executable, "scripts/train.py", "--model", "30m",
                "--max-iters", str(args.max_iters),
                "--batch-size", str(args.batch_size),
                "--seq-len", str(args.seq_len),
                "--eval-interval", str(args.eval_interval),
                "--device", args.device,
                "--seed", str(args.seed),
                "--run-name", run,
                *extra,
            ]
            print(f"\n===== {name} =====", flush=True)
            t0 = time.time()
            rc = subprocess.run(cmd).returncode
            if rc != 0:
                print(f"[失败] {name} 退出码 {rc}")
                continue
            minutes = (time.time() - t0) / 60
        s = json.loads(summary.read_text(encoding="utf-8"))
        rows.append({
            "variant": name,
            "params": s["params"],
            "best_val_loss": s["best_val_loss"],
            "ppl": s["best_ppl"],
            "steps": s["steps"],
            "tokens": s["total_tokens"],
        })

    if not rows:
        print("没有可汇总的结果")
        return

    base = next((r for r in rows if r["variant"] == "baseline"), None)
    print(f"\n{'变体':<10} {'参数量':>9} {'val_loss':>9} {'PPL':>7} {'Δ vs 基线':>10}")
    print("-" * 50)
    for r in rows:
        delta = ""
        if base and r is not base:
            delta = f"{r['best_val_loss'] - base['best_val_loss']:+.4f}"
        print(f"{r['variant']:<10} {r['params']/1e6:8.2f}M {r['best_val_loss']:9.4f} "
              f"{r['ppl']:7.2f} {delta:>10}")

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "model": "30m", "steps": args.max_iters,
        "tokens": rows[0]["tokens"], "seed": args.seed,
        "results": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {out}")


if __name__ == "__main__":
    main()
