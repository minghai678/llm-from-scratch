#!/usr/bin/env bash
# 2x2 因子实验：把「模型规模」和「token/参数比」解耦。
#   预算 A：3.7 tok/param（= 124M 主跑的预算）→ 30M 跑 27k 步 = 110.6M token
#   预算 B：0.68 tok/param（= 30M 消融的预算）→ 124M 跑 2.6k 步 = 85.2M token
# 每组内 baseline / modern 用同一份数据顺序、同一个 seed、同一套超参。
set -euo pipefail
cd "$(dirname "$0")/.."
PY="D:/miniconda/envs/llm-scratch/python.exe"
export PYTHONUNBUFFERED=1
mkdir -p outputs/logs/factorial

run () {
  local log="$1"; shift
  echo "===== $log ====="
  $PY scripts/train.py "$@" 2>&1 | tee "outputs/logs/factorial/$log.log"
}

run 30m-tpp3.7-main   --model 30m --max-iters 27000 --batch-size 8 --seq-len 512 \
                      --eval-interval 1000 --run-name 30m-tpp3.7-main
run 30m-tpp3.7-modern --model 30m --max-iters 27000 --batch-size 8 --seq-len 512 \
                      --eval-interval 1000 --run-name 30m-tpp3.7-modern \
                      --pos-emb rope --norm rmsnorm --mlp swiglu
run 124m-tpp0.68-main   --model 124m --max-iters 2600 --batch-size 2 --grad-accum 16 \
                        --seq-len 1024 --eval-interval 250 --run-name 124m-tpp0.68-main
run 124m-tpp0.68-modern --model 124m --max-iters 2600 --batch-size 2 --grad-accum 16 \
                        --seq-len 1024 --eval-interval 250 --run-name 124m-tpp0.68-modern \
                        --pos-emb rope --norm rmsnorm --mlp swiglu

echo ALL_FACTORIAL_DONE
