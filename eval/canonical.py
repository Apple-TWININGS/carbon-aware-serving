#!/usr/bin/env python3
"""单一事实来源：本仓库全部头条数字，各带产出脚本与口径。

为什么需要这个模块
------------------
本仓库此前把同一批数字**手抄**在多处（`eval/summary.py` 的 REAL 字典、
`README.md`、`RESULTS_PAPER.md`、`replay_energy_correct.py` 的常量，等等）。任何一次
口径修正都只改了其中一两处，于是文档之间开始互相矛盾——`README` 说 full 是 178.1 W、
回放脚本说 189.36 W，而两者都自称「实测」。

本模块把口径收敛到一处。规则：

  1. 能读产物的就读产物，**不手抄**（`load_*` 函数）。
  2. 只能从原始日志算的，在这里写常量，并由 `tests/test_canonical.py` **重算校验**。
  3. 每个数字都标注 `source`（产出脚本）与 `basis`（口径）。口径不同的数字**不放在
     同一层**，避免被无意间比较。
  4. 被取代的旧值不删除，移入 `SUPERSEDED` 并注明取代者与被取代的原因。

用法
----
    python -m eval.canonical          # 打印全部口径与来源
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
J_PER_KWH = 3.6e6

# ---------------------------------------------------------------------------
# 1. 原始产物路径
# ---------------------------------------------------------------------------

P_TRACE = ROOT / "data/carbon/uk_2024_full.csv"
P_SWEEP = ROOT / "data/results/sweep_ext_a800.json"
P_STATES = ROOT / "data/results/power_states_a800.json"
P_WAKE = ROOT / "data/results/wake_cost_a800.json"
P_CONS = ROOT / "data/results/consolidation_a800.json"
P_CURVE = ROOT / "data/results/flexibility_curve.csv"

P_FULL_LOG = ROOT / "casb-real/power_log_load.csv"
P_BRIDGE_LOG = ROOT / "casb-real/measurements_dsa_triton/2026-09-09T065715Z/power_log.csv"

# 四个**尚未执行**的实验的产物路径（见 EXPERIMENTS.md）。
# 它们现在不存在，因此 loader 一律返回 None，而不是给默认值——「未跑」必须是一个
# 可被判定的状态，不能悄悄退化成某个常量。任何分析脚本读到 None 都必须报错退出。
P_LOAD_REGIME = ROOT / "data/results/load_regime_a800.json"    # E1 σ(λ) 相图
P_NODE_POWER = ROOT / "data/results/node_power_a800.json"      # E2 节点级功耗
P_VLLM_LEVERS = ROOT / "data/results/vllm_levers_a800.json"    # E3 vLLM 层级
P_REPEAT = ROOT / "data/results/repeat_a800.json"              # E4 可重复性

PENDING_EXPERIMENTS = {
    "E1": {"path": P_LOAD_REGIME, "question": "σ(λ)：λ* 以上碳信号是否开始起作用"},
    "E2": {"path": P_NODE_POWER, "question": "门控节省在节点级还剩多少（主机功耗）"},
    "E3": {"path": P_VLLM_LEVERS, "question": "层级表在 continuous batching 下是否成立"},
    "E4": {"path": P_REPEAT, "question": "把 §4.5 的「不可分辨」换成实测 CI"},
}


def load_experiment(name: str) -> dict | None:
    """读某个待跑实验的产物；**没跑过就返回 None**，绝不回退到常量。

    `tests/test_paper_boundaries.py` 用 PENDING_EXPERIMENTS 的路径是否存在来判断
    EXPERIMENTS.md 的进度表该不该还写「未跑」。
    """
    import json as _json

    meta = PENDING_EXPERIMENTS[name]
    if not meta["path"].exists():
        return None
    return _json.loads(meta["path"].read_text(encoding="utf-8"))

# ---------------------------------------------------------------------------
# 2. 负载相位校正后的功耗 —— 权威口径
#
# 动机：`power_log_load.csv`（full）负载占比 91%，而 bridge 日志只有 83%。
# 直接比**全窗均值**得到「省电 10.9%」，那其实是**占空比差异**，不是效率差异。
# 只有「负载段均值」才是可比口径。
# ---------------------------------------------------------------------------

IDLE_THR_RAW_W = 100.0     # 原始日志中低于此值视为空转段
CAL = 1.023                # 功耗计校准系数

# 由 tests/test_canonical.py 从原始日志重算校验。
#
# 存**全精度**值：此前存的是四舍五入到 2 位的 193.71，导致 193.71/1.023 = 189.35，
# 而真实值是 189.36——文档与 canonical 因此差 0.01 W，被 test_docs_consistency 抓到。
# 精度损失本身就是一种口径漂移，所以这里保留原始浮点。
LOAD_PHASE_RAW_W = {
    "full": 193.71278378378386,     # casb-real/power_log_load.csv，负载占比 90.9%
    "bridge": 185.35080691642654,   # DSA-Triton run2，负载占比 83.2%
}
LOAD_FRACTION = {"full": 0.909, "bridge": 0.832}
LOAD_PHASE_CAL_W = {k: v / CAL for k, v in LOAD_PHASE_RAW_W.items()}

THROUGHPUT_TOK_S = {"full": 49.9, "bridge": 43.5}

ENERGY_PER_TOKEN_J = {
    k: LOAD_PHASE_CAL_W[k] / THROUGHPUT_TOK_S[k] for k in LOAD_PHASE_RAW_W
}
BRIDGE_ENERGY_PENALTY = ENERGY_PER_TOKEN_J["bridge"] / ENERGY_PER_TOKEN_J["full"] - 1

# ---------------------------------------------------------------------------
# 3. 电源状态与唤醒代价（A800 PCIe 实测）
#
# 注意有三个不同的「空闲」口径，不可混用：
#   idle_serving_W  —— 持 CUDA 上下文 + 模型，即**服务态**空闲。Δe 应该减它。
#   idle_context_W  —— 持上下文、无模型。
#   floor_W         —— 无 CUDA 上下文，卡自己的物理地板。休眠通道只能降到这。
#   idle_prectx_W   —— torch 已导入、尚未建上下文。**最容易误用**：早先的杠杆审计
#                      就是用它做的 Δe 基线，导致 Δe 被高估约 20%（B=1 时）。
#                      注：此处原写「约 17%」，那个百分比其实对应的是**已被取代的
#                      FLOOR_ALT_W(48.53 W)**（16.9%）；换成现用的 45.18 W 后是 19.7%。
#                      百分比跟着被取代的常量走，是文档漂移的又一例
#                      （由 scripts/formula_audit.py 的 B2 检查抓出）。
# ---------------------------------------------------------------------------

POWER_STATES_W = {
    # 无 CUDA 上下文的地板。两次测量给出不同值，取更近、且与闭环直接可比的那次：
    #   measure_context_residual.py（父进程采样、子进程退出）: 45.09 / 45.67 W
    #   measure_power_states.py  S_process_start            : 48.53 W
    # ⚠️ 两者曾同时存在于仓库里（脚本硬编码 45.67、canonical 写 48.53），
    # 导致闭环折算差 24.9 gCO2/1Mtok，被 test_closed_loop_constants_match_artifacts 抓到。
    # 现统一为进程退出后的实测值，旧值另存 FLOOR_ALT_W 并注明来源。
    "floor_W": 45.67,
    "idle_context_W": 70.00,
    "idle_serving_W": 68.98,
    "idle_empty_cache_W": 67.16,
    "idle_prectx_W": 45.18,
}
FLOOR_ALT_W = {"value": 48.53, "source": "measure_power_states.py S_process_start",
               "why_not_used": "与闭环不可直接比较（不同测量会话），且偏高 2.86 W"}
WAKE = {"t_wake_s": 8.72, "extra_J": 107.3, "total_J": 530.6}

# 唤醒代价的三个层级（见 eval/wake_tiers.py）。
#
# ⚠️ 一次自我更正：本仓库此前把 T_cold 记为 7.54 s，那个数**低估**了真实冷启动——
# 它是在已经跑起来的 Python 进程内计时的，漏掉「解释器启动 + import torch +
# import transformers」。改为在子进程外计 wall clock 后，fresh 进程是 11.55 s。
#
# L0 fresh   —— 全新进程，什么都重来（scale-to-zero 的默认场景）
# L1 inproc  —— 进程已在，重建上下文 + 载模型（= 上面 WAKE 那一行）
# L2 sleeper —— 进程常驻、权重在主机 RAM、**不持 CUDA 上下文**
P_WAKE_VARIANTS = ROOT / "data/results/coldstart_variants_a800.json"
P_WAKE_FAST = ROOT / "data/results/fast_wake_a800.json"
P_CTX_RESIDUAL = ROOT / "data/results/context_residual_a800.json"

WAKE_TIERS = {
    "L0_fresh": {"T_s": 11.55, "E_extra_J": 165.9, "retained": "无",
                 "standby_W": 45.7, "sigma_valid": True},
    "L1_inproc": {"T_s": 8.72, "E_extra_J": 107.3, "retained": "解释器 + import",
                  "standby_W": 45.7, "sigma_valid": True},
    "L2_sleeper": {"T_s": 2.54, "E_extra_J": 45.9,
                   "retained": "解释器 + import + 权重在主机 RAM；**持有 CUDA 上下文**",
                   "standby_W": 66.1, "sigma_valid": False},
}

# ⚠️ L2 sleeper 对 σ 框架**无效** —— 这是被测量推翻的一个设计假设。
#
# 设想：常驻进程把权重留主机 RAM、用 .to('cpu')+empty_cache() 释放显存、不销毁 CUDA
# 上下文，从而让 GPU 回地板、唤醒只需 H2D（2.54 s）。
#
# 实测（remote/measure_context_residual.py，父进程连续采样、子进程分阶段操作）：
#     无上下文        45.09 W    ← 地板
#     仅建上下文      65.62 W    +20.53
#     模型在显存      66.35 W    +21.26
#     .to('cpu')+空缓存 66.07 W  +20.98
#     穷尽进程内手段   66.07 W    +20.98   ← 无法回收
#     进程退出后      45.67 W    +0.58    ← 回到地板
#
# **CUDA 上下文本身值 20.5 W，且无法在进程内释放。** 因此 sleeper 的待机功率是
# 66 W 而非地板，σ = 活跃/(活跃+待机) 与常开无异 —— **它只是更快的常开，不是休眠**。
# σ→1 必须靠**进程退出**：worker 服务完即退出，上下文随进程销毁。
CONTEXT_RESIDUAL_W = 20.98
CONTEXT_FLOOR_W = 45.67

# 闭环里把实测功率切成「可门控待机」与「活跃」的阈值。
#
# 它的含义**不是**「多少瓦算空闲」，而是**「进程还在不在」**。因为回地板只能靠
# 进程退出（见上面 CONTEXT_RESIDUAL_W 的实测），所以「可门控」与「进程已退出」
# 是同一件事。实测的两簇功率分得很开：
#
#     无上下文（进程已退出）   45.09 / 45.67 W      ← 可门控
#     仅建上下文（进程还活着） 65.62 W              ← 不可门控
#     模型在显存               66.35 W
#     .to('cpu')+空缓存        66.07 W              ← 穷尽进程内手段也回不去
#
# 阈值只需落在这对簇之间；这个区间内取任何值，当前策略的账目**完全相同**
# （所以早期写死 60.0 在数值上并没有错——错在它没登记、没守卫、也没写明它到底
# 切的是什么）。区间之外则不再成立：
#   · 低于 45.67 → 连进程退出后的地板都算「活跃」
#   · 高于 65.62 → L2 sleeper 的 66.1 W 待机会被判成「活跃」，待机能耗凭空消失，
#                  而它明明是待机（只是不可门控）
#
# 注意后一种情形在 σ 框架下**恰好是对的**：L2 sleeper 的待机不可门控，本就不该
# 计入可搬移份额。所以这条线画在「可门控与否」，不是「是否在干活」。
#
# ⚠️ 上沿用的是「**仅建上下文**」65.62 W，不是「穷尽进程内手段」66.07 W。
# 两者是同一轮测量里的**不同阶段**，残差也不同（20.53 vs 20.98）：
#   45.09 + 20.53 = 65.62   仅建上下文
#   45.09 + 20.98 = 66.07   .to('cpu')+empty_cache 后仍残留
# 划界要的是「进程还活着时的**最低**功率」，即 65.62。
# （曾误用 CONTEXT_RESIDUAL_W 反推上沿，得到 45.67+20.98=66.65 —— 把不同基线
#   和不同阶段混在了一起，是量纲对但口径错的典型。）
CONTEXT_ONLY_W = 65.62
GATEABLE_SPLIT_W = 60.0
GATEABLE_SPLIT_BAND_W = (CONTEXT_FLOOR_W, CONTEXT_ONLY_W)
# 守恒式：split 必须严格落在地板与「进程还活着的最低功率」之间，
# 否则切分失去意义。由 tests/test_gateable_split.py 守卫。

# 闭环实测（remote/serve_closed_loop.py，见 LEVER_AUDIT §E.6）
#
# ⚠️ 本块的 CLOSED_LOOP 与 DEADLINE_SWEEP 都是**修复前阈值**跑的：`carbon_mean` 用的是
# 「偏移→轨迹末尾」的均值而不是视界窗口均值，`carbon_threshold` 因此偏松
# （见 FORMULA_AUDIT.md 的 F1）。引用时只能引其**能量与选择**两列；碳账面列需重跑。
# `data/results/pilot_a800.json`（= 同一轮 12h 运行的中间产物，由 scripts/fetch_pilot.py 取回）
# 是这条记录的原始凭据：它的 carbon_mean=125.119 正是**年均值**，而该 12h 视界的真实均值
# 是 60.21 gCO2/kWh —— 这就是为什么「五次唤醒都远低于均值」那句话在正确基线下不成立。

# 有判别力的轨迹窗口：偏移 1999h 的 12 模拟小时，λ=4 tok/s，跑到队列排空。
# 两个策略的唤醒序列**不同**（否则对照无判别力，见 tests/test_canonical.py）。
CLOSED_LOOP = {
    "trace_offset_h": 1999, "horizon_h": 12, "lam": 4.0, "compression": 240.0,
    "carbon_mean": 119.1, "carbon_threshold": 85.0,
    "always_on_duty": {
        "cycles": 5, "tokens": 163840, "wake_carbon": [44, 45, 65, 151, 202],
        "weighted_wake_carbon": 101.4, "J_per_token": 12.0774,
        "gco2_per_mtok": 399.25,
    },
    "scale_to_zero": {
        "cycles": 4, "tokens": 172672, "wake_carbon": [44, 45, 65, 204],
        "weighted_wake_carbon": 117.1, "J_per_token": 11.4623,
        "gco2_per_mtok": 379.05,
    },
    # 如实记录的负结果：碳感知在**碳强度**上未取胜（+15.5%），
    # 5.1% 的总账优势来自服务了更多 token 从而摊薄待机。
    "carbon_aware_wins_on_carbon": False,
}

# 截止期扫描（remote/sweep_deadlines.py，见 LEVER_AUDIT §E.7）
#
# 同一轨迹窗口（偏移 746h，6 模拟小时，λ=4，满批 32768 token）扫 D。
# 两个反直觉结果：
#   1. **碳选择与总账反向**：D 越小，token 加权唤醒碳强度越低（−17.7% @ D=0.5h），
#      而每 token 的 gCO2 更差（436.26 vs 387.10）。
#   2. **上一轮的 5.1% 优势没有复现**：本窗口上最好只有 −0.6%（D=6h，基本持平）。
#
# ⚠️ 对第 1 条的**读法已更正**（PAPER.md §5.5、LEVER_AUDIT §E.7）：固定视界上的
# **总能耗几乎相同**（991 488 vs 993 793 J，差 0.23%），差别全在**完成度**——
# D=0.5h 那一轮少服务 11.4% 的 token（76 544 vs 86 400），同样的待机摊在更少的活上。
# 按统一 token 目标折算后，整条扫描的能耗只差 0.37%（990 092 ↔ 993 793 J），
# 而碳选择改进了 17.7%。所以正确结论是「选择改进 17.7%，总账只动 0.37%」，
# 即 σ 上限的直接体现，而不是「选择让总账更差」。
# 下面的原始值不动（它们是实测产物），仅在读法上标注。
DEADLINE_SWEEP = {
    "horizon_h": 6.0, "lam": 4.0, "trace_offset_h": 746, "compression": 240.0,
    "baseline_weighted_wake_carbon": 125.3,
    "rows": [
        {"name": "duty", "D_h": 6.0, "cycles": 4, "tokens": 86400,
         "J_per_token": 11.5022, "gco2_per_mtok": 387.10,
         "weighted_wake_carbon": 125.3, "vs_baseline": 0.0},
        {"name": "stz_d0.5", "D_h": 0.5, "cycles": 8, "tokens": 76544,
         "J_per_token": 12.9532, "gco2_per_mtok": 436.26,
         "weighted_wake_carbon": 103.1, "vs_baseline": -0.177},
        {"name": "stz_d1", "D_h": 1.0, "cycles": 7, "tokens": 86272,
         "J_per_token": 11.4893, "gco2_per_mtok": 387.16,
         "weighted_wake_carbon": 109.6, "vs_baseline": -0.125},
        {"name": "stz_d2", "D_h": 2.0, "cycles": 4, "tokens": 86400,
         "J_per_token": 11.4603, "gco2_per_mtok": 386.28,
         "weighted_wake_carbon": 124.0, "vs_baseline": -0.011},
        {"name": "stz_d4", "D_h": 4.0, "cycles": 3, "tokens": 86400,
         "J_per_token": 11.4603, "gco2_per_mtok": 386.16,
         "weighted_wake_carbon": 124.5, "vs_baseline": -0.006},
        {"name": "stz_d6", "D_h": 6.0, "cycles": 3, "tokens": 86400,
         "J_per_token": 11.4594, "gco2_per_mtok": 386.13,
         "weighted_wake_carbon": 124.5, "vs_baseline": -0.006},
    ],
    # 碳选择（唤醒碳强度）与 per-token 总账在本配置下**反向**（原始产物如此）。
    # ⚠️ 但这条反向**不是**「短 D 的代价」：见本段上方的说明——固定视界上的总能耗只差
    # 0.23%，差异来自完成度（D=0.5h 少服务 11.4% 的 token）。这里的实测能量也不支持
    # 「冷启动摊不回来」：d0.5 的 E_active = 9364 J **低于** duty 的 9834 J，
    # 其总碳 33.393 g 也**低于** duty 的 33.445 g。标记保留，仅表示 per-token 口径下的
    # 原始关系，供 test_canonical 的守卫钉住产物。
    "carbon_selection_and_total_anticorrelated": True,
    # 上一轮 12h 窗口上观察到的 5.1% 优势**未复现**。
    "round2_advantage_replicated": False,
}

# 跨物理实例复现检验（eval/replication_check.py）
#
# 本仓库全部结论产自**一张 A800**。若杠杆数字只在那一张卡上成立就没有意义，
# 因此克隆出第二张物理 A800 后重跑同一套扫描，验证结论是结构性的还是卡特有的。
#
# ⚠️ 比对时不能直接用两次运行各自打印的 ΔJ/tok：审计脚本在建立 CUDA 上下文**之前**
# 测空闲，得到的是 pre-context 地板（卡1 45.18 / 卡2 43.51 W），而 Δe 的基线应是
# 服务态空闲（68.98 W）。本表用**同一基线**重算两条曲线。
REPLICATION = {
    "card1": "sweep_ext_a800.json",
    "card2": "sweep_ext_rep2_a800.json",
    "baseline_W": 68.98,
    "max_load_power_dev": 0.034,
    "max_throughput_dev": 0.029,
    "batch_span": {"card1": 70.6, "card2": 69.3, "rel_dev": -0.018},
    "prompt_len_ratio": {"card1": 1.129, "card2": 1.160},
    "out_len_ratio": {"card1": 1.028, "card2": 1.008},
    "precontext_idle_W": {"card1": 45.18, "card2": 43.51},
    # 结论：**结构性结论可复现**（跨度、排序、方向在两张卡上一致）；
    # 但 Δe 的**绝对值**必须按卡标定——空闲地板本身两卡相差约 1.7 W。
    "structural_conclusions_replicate": True,
    "absolute_values_need_per_card_calibration": True,
}
# 冷启动阶段分解（中位，见 remote/measure_coldstart_variants.py）
COLDSTART_PHASES_S = {
    "weight_load": 5.35, "import_transformers": 2.68, "import_torch": 1.58,
    "first_token": 0.49, "tokenizer": 0.30, "cuda_context": 0.26,
    "interpreter": 0.89,
}

# ---------------------------------------------------------------------------
# 4. 被取代的旧值（保留以备审计；**不得再作为结论引用**）
# ---------------------------------------------------------------------------

SUPERSEDED = {
    "power.full_window_mean_calibrated_W": {
        "value": 178.13, "replaced_by": "LOAD_PHASE_CAL_W['full'] (189.36 W)",
        "why": "全窗均值被空转样本稀释，且与 bridge 的占空比不同，不可比",
    },
    "power.bridge_window_mean_calibrated_W": {
        "value": 160.38, "replaced_by": "LOAD_PHASE_CAL_W['bridge'] (181.18 W)",
        "why": "同上；「省电 10.9%」正是由此产生",
    },
    "power.bridge_estimated_W": {
        "value": 120.0, "replaced_by": "LOAD_PHASE_CAL_W['bridge'] (181.18 W)",
        "why": "估算值（0.68×full），从未实测；Table 1 用它算出了 +3.08%",
    },
    "power.full_raw_W": {
        "value": 182.23, "replaced_by": "LOAD_PHASE_RAW_W['full'] (193.71 W)",
        "why": "全窗均值口径，未做负载相位切分",
    },
    "dsa_bridge.energy_per_token_J": {
        "value": 3.6483, "replaced_by": f"ENERGY_PER_TOKEN_J['bridge'] "
                                        f"({ENERGY_PER_TOKEN_J['bridge']:.4f})",
        "why": "用 158.7 W 全窗均值；负载段校正后为 181.18 W",
    },
}

# ---------------------------------------------------------------------------
# 4b. E4 重复测量（A800，n=5，产自 remote/repeat_and_ci.py，见 EXPERIMENTS.md E4）
#
# `data/results/repeat_a800.json`：35 行、2 个会话。这是本仓库**唯一**带重复的测量，
# 因此也是唯一能给出置信区间、能判定"某条差异是否可分辨"的依据。
#
# 它改了两处此前的口径：
#   1. **门控节省**：canonical 那对 (68.98/45.67) 给出 33.8%，那是**某一个会话**的口径；
#      5 次重复实测是 28.6% [27.2%, 30.0%]。差距全部来自空闲/地板这一对取值
#      （本次会话标定为 66.65/46.62 → 余量上限 30.0%）。论文因此不再把 33.7% 当结论。
#   2. **"三条路径吻合到 0.03%"**：那三条**共用同一个地板常量 45.67 W**（两条是模型，
#      一条是闭环的 as-run 值），并不是三次独立测量。按本次会话地板重算后，
#      闭环 11.6902 与门控模型 12.5503 相差 −6.85% [−1.04, −0.68] J/token，
#      而本设置对该差值的分辨率是 ±1.43%——比 0.03% 粗 48 倍。
#
# 逐量 95% CI 与"能否分辨"的判定见 `eval/uncertainty.py`（写 data/results/uncertainty.json）。
REPEATS = {
    "source": "data/results/repeat_a800.json",
    "n_repeats": 5,
    "seed": 20260101,
    "lam": 4.0,
    "delta_e": {                      # J/token，负载段增量能量
        "B=1": {"mean": 2.514, "ci": (2.463, 2.565), "sd": 0.04119},
        "B=16": {"mean": 0.1686, "ci": (0.1650, 0.1722), "sd": 0.002902},
        "B=64": {"mean": 0.05388, "ci": (0.05342, 0.05433), "sd": 0.0003668},
        "B=256": {"mean": 0.03357, "ci": (0.03316, 0.03399), "sd": 0.000333},
    },
    "batch_span": {"mean": 74.88, "ci": (72.82, 76.95), "sd": 1.663,
                   "note": "原静态扫描为 70.6×；CI 不含 70.6，点估计 +6%"},
    "always_on_J_per_token": {"mean": 17.5858, "ci": (17.0109, 18.1607), "sd": 0.4631},
    "gated_J_per_token": {"mean": 12.5503, "ci": (12.3705, 12.7302), "sd": 0.1449},
    "closed_loop_J_per_token": {
        "mean": 11.6902, "ci": (11.6830, 11.6973), "sd": 0.005745,
        "note": "按**本次会话**地板 46.62 W 重算；闭环自己那次的 as-run 值是 "
                "11.4553（地板 45.67 W）"},
    "closed_loop_minus_gated": {
        "diff": -0.8601, "rel": -0.0685, "ci": (-1.0401, -0.6802),
        "note": "两构造不同：闭环是活服务跑出来的，门控是 P_floor/λ + Δe 的两项式模型；"
                "差值可分辨（CI 不跨 0）"},
    "gating_saving": {"mean": 0.2861, "ci": (0.2721, 0.3001), "sd": 0.01129,
                      "canonical_pair_value": 0.3371,
                      "note": "canonical 的 33.7% 只用 68.98/45.67 这一对；"
                              "本次会话标定对 66.65/46.62 给出 30.0% 上限"},
    "sigma_at_lam4_B256": {"mean": 0.00191, "ci": (0.001825, 0.001996),
                           "note": "与 canonical 算术值 0.198% 一致（CI 含之）"},
    "session_idle_W": {               # 同会话四态标定（两次会话，每态约 50–60 个样本）
        "serving": {"session0": 67.15, "session1": 66.65},
        "process_exit_floor": {"session0": 46.92, "session1": 46.62},
        "context_only": {"session0": 67.44, "session1": 67.05},
        "pre_context": {"session0": 46.61, "session1": 46.43},
    },
    # 同一逻辑状态在不同会话/不同脚本里的散布——"分辨底线"的来源
    "cross_session_spread_rel": {"serving": 0.039, "process_exit_floor": 0.074,
                                 "context_only": 0.065, "pre_context": 0.031},
    "within_session_sd_rel": {"batch_256": 0.0068, "always_on": 0.0115,
                              "gated": 0.0069, "closed_loop": 0.0005},
    "between_session_sd_rel": {"batch_256": 0.0126, "always_on": 0.0385,
                               "gated": 0.0156, "closed_loop": None},
}

# ---------------------------------------------------------------------------
# 5. 从产物加载的分析（不手抄）
# ---------------------------------------------------------------------------


def load_carbon() -> dict:
    """真实 UK 2024 碳强度轨迹。"""
    vals: list[float] = []
    with P_TRACE.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            vals.append(float(row["carbon_intensity_gco2_kwh"]))
    return {"path": str(P_TRACE.relative_to(ROOT)), "n": len(vals),
            "mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals),
            "interval_s": 1800.0, "values": vals}


def load_sweep() -> dict:
    """杠杆扫描（A 部分）。"""
    return json.loads(P_SWEEP.read_text(encoding="utf-8"))


def load_curve() -> list[dict]:
    """灵活性–碳曲线（B 部分）。"""
    with P_CURVE.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_consolidation() -> dict:
    """Consolidation 测量：K 个模型常驻时的空闲功率与共驻吞吐。

    关键结论：空闲基线是**每卡**的。K 从 1 到 4，空闲功率只涨 5.3%，
    而显存线性增长。因此每租户空闲成本随 K 摊薄为 1/K。
    """
    d = json.loads(P_CONS.read_text(encoding="utf-8"))
    idle = {r["K"]: r["power_W"] for r in d["rows"] if r["kind"] == "idle"}
    mem = {r["K"]: r["mem_MiB"] for r in d["rows"] if r["kind"] == "idle"}
    return {"pre_load_W": d["pre_load_idle_W"], "idle_W": idle, "mem_MiB": mem,
            "serve": [r for r in d["rows"] if r["kind"] == "serve"]}


def idle_sharing() -> dict:
    """空闲共享度：P_idle(K) 相对 K×P_idle(1) 的比值。

    1.0 表示完全线性（空闲不共享）；≈1/K 表示完全共享。
    """
    c = load_consolidation()
    base = c["idle_W"][1]
    return {K: c["idle_W"][K] / (base * K) for K in sorted(c["idle_W"])}


def lever_ranges() -> dict:
    """每个旋钮的 Δe 动态范围（用服务态空闲做基线）。"""
    doc = load_sweep()
    idle = POWER_STATES_W["idle_serving_W"]

    def de(r: dict) -> float:
        return (r["load_W"] - idle) / r["tok_per_s"]

    rows = doc["rows"]
    bt = sorted([r for r in rows if r["kind"] == "batch"
                 and r["dtype"] == "bfloat16"], key=lambda r: r["batch"])
    pl = sorted([r for r in rows if r["kind"] == "prompt_len"
                 and r["dtype"] == "bfloat16"], key=lambda r: r["prompt_chars"])
    ol = sorted([r for r in rows if r["kind"] == "out_len"
                 and r["dtype"] == "bfloat16"], key=lambda r: r["new_tokens"])
    out = {}
    if bt:
        out["batch"] = de(bt[0]) / de(bt[-1])
    if len(pl) >= 2:
        out["prompt_len"] = de(pl[-1]) / de(pl[0])
    if len(ol) >= 2:
        out["out_len"] = de(ol[-1]) / de(ol[0])
    dts = []
    for b in sorted({r["batch"] for r in rows if r["kind"] == "batch"}):
        a = [r for r in rows if r["kind"] == "batch" and r["dtype"] == "bfloat16"
             and r["batch"] == b]
        c = [r for r in rows if r["kind"] == "batch" and r["dtype"] == "float16"
             and r["batch"] == b]
        if a and c:
            dts.append(de(c[0]) / de(a[0]))
    if dts:
        out["dtype"] = sum(dts) / len(dts)
    return out


def main() -> int:
    c = load_carbon()
    print("=" * 78)
    print("canonical：本仓库头条数字的单一事实来源")
    print("=" * 78)
    print(f"[碳] {c['path']}  n={c['n']}  mean={c['mean']:.1f}  "
          f"min={c['min']:.1f}  max={c['max']:.1f} gCO2/kWh")
    print(f"     来源: scripts/fetch_carbon.py")

    print("\n[功耗：负载相位校正后 —— 权威口径]")
    print(f"     {'模式':<8}{'原始 W':>10}{'校准 W':>10}{'tok/s':>9}{'J/token':>11}")
    for k in ("full", "bridge"):
        print(f"     {k:<8}{LOAD_PHASE_RAW_W[k]:>10.2f}{LOAD_PHASE_CAL_W[k]:>10.2f}"
              f"{THROUGHPUT_TOK_S[k]:>9.1f}{ENERGY_PER_TOKEN_J[k]:>11.4f}")
    print(f"     来源: eval/audit_power_loadphase.py")
    print(f"     bridge 每 token 能量高 {BRIDGE_ENERGY_PENALTY:+.1%}")

    print("\n[功率态 —— 四个不同口径，不可混用]")
    for k, v in POWER_STATES_W.items():
        print(f"     {k:<24}{v:>8.2f} W")
    print(f"     来源: remote/measure_power_states.py")
    print(f"     Δe 的基线必须用 idle_serving_W；用 idle_prectx_W 会高估 Δe ~17%")

    print(f"\n[唤醒] T_wake={WAKE['t_wake_s']} s  额外能量={WAKE['extra_J']} J  "
          f"总={WAKE['total_J']} J")
    print(f"       来源: remote/measure_wake_cost.py")

    print("\n[杠杆动态范围]")
    for k, v in sorted(lever_ranges().items(), key=lambda x: -x[1]):
        print(f"     {k:<14}{v:>8.2f}×")
    print(f"       来源: eval/lever_summary.py")

    print(f"\n[被取代的旧值 —— 不得再作为结论引用，共 {len(SUPERSEDED)} 条]")
    for k, v in SUPERSEDED.items():
        print(f"     {k}\n        旧值 {v['value']}  →  新值 {v['replaced_by']}"
              f"\n        原因: {v['why']}")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
