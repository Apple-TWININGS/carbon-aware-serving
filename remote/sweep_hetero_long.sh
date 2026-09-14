#!/bin/bash
# 长视界异质 deadline 对照。
#
# 为什么换长视界
# --------------
# 6h 视界那轮：慢件攒成了大批，但**都是被视界的排空条件逼出来的**
# （t_sim=6.10h/6.76h，碳 164/146，落在全窗口最脏的时刻）。
# 因为慢件 deadline 是 6h，而视界正好也是 6h —— deadline 与视界重合，
# 慢件根本没有「等低碳」的空间。
#
# 本轮到 24h 视界：慢件 deadline 仍为 6h，于是它**有 4 倍的余地**去等一个
# 低碳的 6h 窗口。这才真正检验「分流能否解耦等低碳与摊薄冷启动」。
#
# 轨迹窗口按 eval/pick_trace_window.py --horizon-h 24 挑：
#   偏移 1995h，均 109.8，高碳段 145.2 / 低碳段 45.4，可降幅 58.7%
set -u
cd /root/autodl-tmp/lever_audit

H=${1:-24}
OFF=${2:-1995}
C=${3:-240}

COMMON="--policy scale_to_zero --horizon-h $H --compression $C --trace-offset-h $OFF \
--lam 4 --trace /root/autodl-tmp/lever_audit/uk_2024_full.csv \
--model /root/autodl-tmp/models/Qwen2.5-7B-Instruct"

run() {
  local frac="$1" du="$2" dp="$3" tag="$4"
  local out="/root/autodl-tmp/lever_audit/long_${tag}.json"
  # 幂等：产物非空就跳过。断线重跑时不会浪费已完成（~7 分钟/配置）的配置。
  if [ -s "$out" ]; then
    echo
    echo "############ $tag  已存在，跳过  ($out)"
    return 0
  fi
  echo
  echo "############ $tag  (urgent_frac=$frac, D_urgent=${du}h, D_patient=${dp}h, H=${H}h)"
  # shellcheck disable=SC2086
  PYTHONUNBUFFERED=1 /root/miniconda3/bin/python serve_closed_loop.py $COMMON \
    --urgent-frac "$frac" --deadline-urgent-h "$du" --deadline-patient-h "$dp" \
    --out "$out" 2>&1 \
    | grep -E '周期|服务 token|占空比|warn|策略 '
}

# ⚠️ 长任务必须脱离 SSH 会话，否则本机断网/断电 → SIGHUP → 远端进程被杀。
# 踩过的坑：24h 视界这轮跑了约 20 分钟，用户本机断电，SSH 断开，进程被杀，
# 只完成第一个配置就全丢了。正确用法：
#     nohup bash sweep_hetero_long.sh 24 1995 240 > long.log 2>&1 &
run 0    0.5  6    homog
run 0.3  0.5  6    hetero30
run 0.5  0.25 6    hetero50
# ⚠️ 缺了这个对照，整轮实验回答不了它自己的问题。
#
# urgent_frac=0 的 homog 里**所有**请求都是 patient（D=6h），所以拿它和 hetero30 比，
# 混进了「deadline 组合不同」这个变量，而不是只比「分流有没有用」。
# 要隔离分流本身的价值，需要一条**全 urgent**（D=0.5h）的基线：
# 它代表「不做分流、所有请求都按最紧的 deadline 处理」。
#   若 hetero30 优于 homog_urgent → 分流确实把 patient 从 urgent 的唤醒节奏里解耦了出来；
#   若只在 homog(全 patient) 与 hetero30 之间比 → 那个差只是 deadline 松紧之差。
run 1.0  0.5  6    homog_urgent
echo
echo "===== 完成 ====="
ls -l /root/autodl-tmp/lever_audit/long_*.json
