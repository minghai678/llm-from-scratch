#!/usr/bin/env bash
# 串行跑三组成对评估（124M 预训练 / 30M 消融 / SFT），结果写 outputs/paired_*.json
set -euo pipefail
cd "$(dirname "$0")/.."
PY="D:/miniconda/envs/llm-scratch/python.exe"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs/paired

$PY scripts/eval_paired.py \
  --ckpts models/124m-main/best.pt models/124m-modern/best.pt \
  --labels 基线 modern --batches 256 --out outputs/paired_124m.json \
  2>&1 | tee outputs/logs/paired/124m.log

$PY scripts/eval_paired.py \
  --ckpts models/ablate-baseline/best.pt models/ablate-rope/best.pt \
          models/ablate-rmsnorm/best.pt models/ablate-swiglu/best.pt \
          models/ablate-modern/best.pt \
  --labels baseline rope rmsnorm swiglu modern --batches 256 \
  --out outputs/paired_ablation.json \
  2>&1 | tee outputs/logs/paired/ablation.log

$PY scripts/eval_paired.py --sft \
  --ckpts models/sft-124m/best.pt models/sft-124m-modern/best.pt \
  --labels 基线+SFT modern+SFT --batches 256 --out outputs/paired_sft.json \
  2>&1 | tee outputs/logs/paired/sft.log

echo ALL_PAIRED_DONE
