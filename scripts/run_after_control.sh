#!/usr/bin/env bash
# seeds 结束后的串行链：控制格 -> 解码扫描 -> 逐位置损失 -> 预算图 -> 运行清单
set -u
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1
PY=D:/miniconda/envs/llm-scratch/python.exe
mkdir -p outputs/logs

echo "== control $(date +%H:%M)"
bash scripts/run_control.sh > outputs/logs/ctrl_run.log 2>&1 || { echo "CONTROL FAILED"; exit 1; }
echo "== decoding $(date +%H:%M)"
"$PY" -u scripts/eval_decoding.py --out outputs/decoding.json > outputs/logs/decoding.log 2>&1 || echo "DECODING FAILED"
echo "== position $(date +%H:%M)"
"$PY" -u scripts/analyze_position.py --out outputs/position_loss.json > outputs/logs/position.log 2>&1 || echo "POSITION FAILED"
echo "== budget $(date +%H:%M)"
"$PY" -u scripts/plot_budget.py > outputs/logs/budget.log 2>&1 || echo "BUDGET FAILED"
echo "== run table $(date +%H:%M)"
"$PY" -u scripts/make_run_table.py > outputs/logs/run_table.log 2>&1 || echo "RUNTABLE FAILED"
echo "ALL_DONE $(date +%H:%M)"
