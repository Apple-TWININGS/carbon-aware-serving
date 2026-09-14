#!/bin/bash
# 异质 deadline 对照：同一轨迹窗口下，急/慢两类请求混合 vs 均质。
#
# 假设（来自第 3 轮的负结果）
# --------------------------
# 截止期扫描发现「碳选择与总账反向」：D 越小唤醒碳强度选得越好，但总 gCO2/token
# 更差。机制是**同一批工作既要等低碳、又要摊薄冷启动**，两个目标绑在一根绳上。
#
# 若把到达分成急件（deadline 短）与慢件（deadline 长），就有机会解耦：
#   急件 → 够批就走，不挑碳
#   慢件 → 攒大批，等低碳
# 本脚本测这个假设能否翻正上面的负结果。
#
# 三档：均质基线 / 30% 急件 / 50% 急件
set -u
cd /root/autodl-tmp/lever_audit

COMMON="--policy scale_to_zero --horizon-h 6 --compression 240 --trace-offset-h 746 \
--lam 4 --trace /root/autodl-tmp/lever_audit/uk_2024_full.csv \
--model /root/autodl-tmp/models/Qwen2.5-7B-Instruct"

run() {
  local frac="$1" du="$2" dp="$3" tag="$4"
  echo
  echo "############################# $tag (urgent_frac=$frac, D_urgent=${du}h, D_patient=${dp}h)"
  # shellcheck disable=SC2086
  PYTHONUNBUFFERED=1 /root/miniconda3/bin/python serve_closed_loop.py $COMMON \
    --urgent-frac "$frac" --deadline-urgent-h "$du" --deadline-patient-h "$dp" \
    --out "/root/autodl-tmp/lever_audit/hetero_${tag}.json" 2>&1 \
    | grep -E '周期|服务 token|占空比|warn|折算口径|策略 '
  echo "退出码: $?"
}

run 0    0.5  6    homog
run 0.3  0.5  6    hetero30
run 0.5  0.25 6    hetero50
echo
echo "===== 全部完成 ====="
ls -l /root/autodl-tmp/lever_audit/hetero_*.json
