#!/usr/bin/env bash
# 控制格：124M、2,048 万 token、seq 512、bs 8、5,000 步
# 与 30M@0.68 同 token 数、同步数、同序列长度，只变规模
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=D:/miniconda/envs/llm-scratch/python.exe
mkdir -p outputs/logs

"$PY" -u scripts/train.py --model 124m --max-iters 5000 --batch-size 8 --seq-len 512 \
  --eval-interval 250 --run-name 124m-ctrl20m-main 2>&1 | tee outputs/logs/ctrl20m_main.log
"$PY" -u scripts/train.py --model 124m --max-iters 5000 --batch-size 8 --seq-len 512 \
  --eval-interval 250 --pos-emb rope --norm rmsnorm --mlp swiglu \
  --run-name 124m-ctrl20m-modern 2>&1 | tee outputs/logs/ctrl20m_modern.log
"$PY" -u scripts/eval_paired.py \
  --ckpts models/124m-ctrl20m-main/best.pt models/124m-ctrl20m-modern/best.pt \
  --labels baseline modern --batch-size 8 --block-size 512 \
  --out outputs/paired_ctrl20m.json 2>&1 | tee outputs/logs/ctrl20m_eval.log
echo "CONTROL DONE"
