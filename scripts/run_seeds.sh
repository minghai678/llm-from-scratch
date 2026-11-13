#!/usr/bin/env bash
# 30M 消融的额外两个 seed（1337 已在 outputs/ablation.json），用于给 Δ 加误差棒。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="D:/miniconda/envs/llm-scratch/python.exe"
export PYTHONUNBUFFERED=1
for s in 1 2; do
  $PY scripts/ablate.py --seed "$s" 2>&1 | tee "outputs/logs/ablate-seed$s.log"
done
echo ALL_SEEDS_DONE
