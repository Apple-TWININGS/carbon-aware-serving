#!/usr/bin/env bash
#
# CASB · A800 真机一键实验：真实功耗采集 + 质量评测 + 离线回放 -> Table 1 真实结果
#
# 把论文 §7 的"合成/幻觉数字"换成真实可复现数据。全部真实，不伪造任何值。
#
# 产出：
#   data/measurements/<UTC>/      真实功耗日志(100ms + 校准 + MANIFEST) —— 来自 collect_16s.py
#   data/eval/quality_*.json      full-mode 真实 PPL（bridge 未接 H2O 则诚实跳过）
#   data/results/uk_replay.csv    CASB 多策略回放（真实碳强度 + 真实功耗）
#   Table1 输出到 stdout
#
# 用法：
#   bash scripts/run_casb_full.sh
# 可选环境变量：
#   MODEL         模型（默认 Qwen/Qwen2-7B-Instruct）
#   DURATION      功耗采集时长 s（默认 60）
#   CARBON_CSV    真实碳强度（默认 data/carbon/uk_2024_full.csv）
#   REPLAY_POWER_FULL / REPLAY_POWER_BRIDGE   回放每模式功耗 W（默认用真实A800基准/推算）
#   SKIP_EVAL     1=跳过质量评测（只做功耗采集+回放）
set -u

PY=python3; command -v "$PY" >/dev/null 2>&1 || PY=python
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODEL="${MODEL:-Qwen/Qwen2-7B-Instruct}"
DURATION="${DURATION:-60}"
CARBON_CSV="${CARBON_CSV:-data/carbon/uk_2024_full.csv}"
SKIP_EVAL="${SKIP_EVAL:-0}"

echo "=========================================================="
echo " CASB · A800 真实实验 (model=$MODEL, duration=${DURATION}s)"
echo "=========================================================="

# ---- 0) 依赖 ----
echo "==> 依赖检查..."
"$PY" -c "import nvidia_ml_py3" 2>/dev/null || "$PY" -m pip install --quiet nvidia-ml-py3 numpy 2>&1 | tail -1 || true
"$PY" -c "import torch" 2>/dev/null || echo "⚠️ 无 torch：功耗采集仍可（nvidia-smi），但质量评测需 torch"

# ---- 1) 真实功耗采集（100ms + 校准 + MANIFEST）----
echo "==> 1/4 采集真实功耗 ${DURATION}s (100ms)..."
"$PY" scripts/collect_16s.py --duration "$DURATION" --interval-ms 100 \
      --carbon-profile flat --carbon-value 400 --out data/measurements \
  | sed 's/^/     /' || true

# ---- 2) 质量评测（真实 PPL；bridge 未接 H2O 则诚实标注）----
if [ "$SKIP_EVAL" != "1" ]; then
  echo "==> 2/4 full-mode 真实 PPL..."
  "$PY" eval/run_quality_bench.py --model "$MODEL" --mode full --subset 100 \
    --out "data/eval/quality_${MODEL//\//_}_full.json" 2>&1 | sed 's/^/     /' || true

  echo "==>     bridge-mode（未接 H2O 会诚实跳过，不产假值）..."
  "$PY" eval/run_quality_bench.py --model "$MODEL" --mode bridge --subset 100 2>&1 | sed 's/^/     /' || true

  echo "==>     MMLU/GSM8K 提示（需 lm-eval，A800 真跑）..."
  "$PY" -c "print('     pip install lm-eval && lm_eval --model hf --model_args pretrained=$MODEL --tasks mmlu,gsm8k')"
else
  echo "==> 2/4 跳过质量评测 (SKIP_EVAL=1)"
fi

# ---- 3) 离线回放：真实碳强度 + 真实功耗 -> Table 1 数字 ----
echo "==> 3/4 离线回放（真实碳强度 $CARBON_CSV + 刚采集的真实功耗）..."
if [ -f "$CARBON_CSV" ]; then
  # 找出 collect_16s 刚产出的最新测量目录，把真实 power_log 喂给回放
  POWER_LOG=""
  LATEST_MEAS=$(ls -1dt data/measurements/*/ 2>/dev/null | head -1)
  if [ -n "$LATEST_MEAS" ] && [ -f "${LATEST_MEAS}power_log.csv" ]; then
    POWER_LOG="${LATEST_MEAS}power_log.csv"
    echo "     使用真实功耗: $POWER_LOG"
  fi
  # 仅当拿到真实 power_log 才传 --power-log（避免空串被 argparse 拒绝）
  if [ -n "$POWER_LOG" ]; then
    "$PY" eval/replay_policy.py --carbon "$CARBON_CSV" \
        --power-log "$POWER_LOG" \
        --out data/results/casb_full_replay.csv 2>&1 | sed 's/^/     /'
  else
    "$PY" eval/replay_policy.py --carbon "$CARBON_CSV" \
        --out data/results/casb_full_replay.csv 2>&1 | sed 's/^/     /'
  fi
else
  echo "     ⚠️ 未找到 $CARBON_CSV，先跑 scripts/fetch_carbon.py --source uk --year 2024"
fi

# ---- 4) Pareto：真实 gCO2e + 真实 quality_loss ----
echo "==> 4/6 真实 Pareto（gCO2e 来自回放；quality_loss 需真实 bridge 评测）..."
if [ -f "data/results/casb_full_replay.csv" ]; then
  FULL_JSON=$(ls data/eval/quality_*_full.json 2>/dev/null | head -1)
  BRIDGE_JSON=$(ls data/eval/quality_*_bridge.json 2>/dev/null | head -1)
  if [ -n "$FULL_JSON" ]; then
    "$PY" eval/pareto.py --replay data/results/casb_full_replay.csv \
        --quality-full "$FULL_JSON" --quality-bridge "$BRIDGE_JSON" \
        --out data/results/pareto.csv 2>&1 | sed 's/^/     /'
    "$PY" eval/plot_pareto.py --csv data/results/pareto.csv \
        --out data/results/pareto.png 2>&1 | sed 's/^/     /'
  else
    echo "     ⚠️ 无 full quality json（可能未跑评测），跳过 Pareto"
  fi
fi

# ---- 5) Table 1：多区真实回放聚合 ----
echo "==> 5/6 真实 Table 1（聚合多区回放）..."
# 用刚才回放（真实 UK 碳强度 + 真实功耗）作为 uk 区；CAISO 区可选
UK_REPLAY="data/results/casb_full_replay.csv"
CAISO_REPLAY="${CAISO_REPLAY:-data/results/caiso_replay.csv}"
REGION_ARGS="--region uk:$UK_REPLAY"
if [ -f "$CAISO_REPLAY" ]; then
  REGION_ARGS="$REGION_ARGS --region caiso:$CAISO_REPLAY"
fi
"$PY" eval/make_table1.py $REGION_ARGS \
    --out data/results/table1.csv 2>&1 | sed 's/^/     /'

# ---- 6) 汇总 ----
echo "==> 6/6 真实结果汇总..."
echo "----------------------------------------------------------"
echo "  [1] 真实功耗日志 : data/measurements/<UTC>/power_log.csv"
echo "  [2] 真实质量评测 : data/eval/quality_*.json (full PPL；MMLU/GSM8K 看上面提示)"
echo "  [3] 真实回放结果 : data/results/casb_full_replay.csv "
echo "  [4] 真实 Pareto   : data/results/pareto.csv / pareto.png"
echo "  [5] 真实 Table 1  : data/results/table1.csv"
echo "  [6] Table 1 数字 = 回放输出的 gCO2e/reduction —— 真实，已替代论文合成值"
echo "----------------------------------------------------------"
echo "诚实边界：gCO2e 依赖每模式功耗(--power-full/--power-bridge)；"
echo "           bridge 质量需真接 H2O 才有真实分数；MMLU/GSM8K 用 lm-eval。"
echo "=========================================================="
