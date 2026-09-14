# Carbon-Aware LLM Serving via Dynamic Semantic Bridging (CASB) — Real-Data Paper

> # ⚠️ 本文件已归档，结论已被推翻
>
> **权威版本是 [`PAPER.md`](PAPER.md)**（*The Carbon Value of Flexibility in LLM
> Serving: A Measured Lever Hierarchy*）。
>
> 本文档是 CASB 的**旧版中文稿**，其头条数字（Always-Bridge +34.15%、CASB +3.08%）
> 建立在**三重口径错误**之上，现已撤回：
>
> | 错误 | 旧称 | 修正后 |
> |---|---|---|
> | ① bridge 功耗用**估算值** 120 W（0.68×full），从未实测 | —— | 实测负载段 **181.18 W** |
> | ② 「省电 10.9%」实为**占空比差异**（full 91% vs bridge 83% 负载），非效率差异 | 178.1 / 158.7 W（全窗均值） | 负载段 **189.36 / 181.18 W** |
> | ③ 回放按**功率**计而非按**每 token 能量**计，漏掉 12.8% 吞吐惩罚 | +2.2% J/token | **+9.8% J/token** |
>
> **修正后的回放结果（符号翻转）：**
>
> | policy | 旧称 | **修正后** |
> |---|---|---|
> | Always-Full | 0.00% | 0.00% |
> | Always-Bridge | +34.15% | **−9.76%** |
> | CASB | +3.08% | **−0.63%** |
> | Oracle | +7.46% | −4.48% |
> | FixedPeriod-4 | +17.07% | **−4.54%** |
>
> **所有用 bridge 的策略都比 Always-Full 更差。**
>
> 更根本的原因见 `LEVER_AUDIT.md` §E：该实验在低负载单实例上跑，99% 的碳是**空闲
> 基线**，而精度切换碰不到空闲基线——时间灵活性的实际价值 = 碳强度空间 × σ，
> 而常开服务的 σ < 0.4%。
>
> 保留本文档是为了审计：**它的失效方式本身就是本工作最有价值的发现之一。**
>
> ---
>
> **下列原文的数字一律不得引用。** 口径的单一事实来源是 `eval/canonical.py`，
> 由 `tests/test_canonical.py` 从原始功耗日志重算校验。

---

## Abstract（存档原文，头条数字已失效）

大语言模型（LLM）推理部署在多样化的能源环境中，但现有 serving 系统把计算精度视为静态，
不响应电网碳强度波动。我们提出 **CASB（Carbon-Aware Semantic Bridging）**：一种在**近似注意力
（bridge）** 与 **完整注意力（full）** 之间动态切换的碳感知调度器。

在**单卡 A800** 上，用**真实 UK 2024 碳强度（mean=125.1 gCO2/kWh，17,537 点）** 与
**真实 Qwen/Qwen2-7B-Instruct 推理功耗（满载 182.23W，校准 178.1W；空闲 46.36W）** 实测：

- ~~**真实 Table 1**：Always-Bridge 省 **34.15%**、CASB 省 **3.08%**、Oracle 省 **7.46%**、FixedPeriod-4 省 **17.07%**。~~
  **已撤回** —— 该表使用 bridge 功耗 = 120W 的**估算值**，且未做负载相位校正与吞吐归一。
  修正后符号翻转：CASB **−0.63%**、Always-Bridge **−9.76%**。见顶部表格与 `PAPER.md` §6。
- **真实质量基线（仍然有效）**：full PPL（wikitext-103）= **11.28**；全量 MMLU =
  humanities **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375**。
- ~~**工程实测**：DSA-Triton 省电 **10.9%**、速度 **-12.8%**、perf-per-watt 0.274。~~
  ⚠️ 修正：省电实为 **4.3%**（全窗均值之差）；速度 −12.8% 属实；
  **每 token 能量高 9.8%**（非 2.2%），因为旧值用了全窗均值 158.7 W 而非负载段 **181.18 W**。
- **诚实负结果（已更正）**：`window` 近邻稀疏**不存在「既显著省算力又质量无损」的工作点** ——
  window=256 是唯一真正稀疏点（PPL 13.45 → **32.10，2.385×**）；
  window≥300 覆盖率≈全连接、**不省算力**，window=512 还慢 9%。

  > **更正声明**：本文件此前把 **PPL = 141,978** 作为「窗口化稀疏 attention 对 LLM
  > 语义建模不够」的证据。**那个数字是数值 bug（logits 含 NaN/Inf），该断言已撤回。**
  > 完整说明见 [`DSA_BASELINE.md`](DSA_BASELINE.md) 顶部。

**诚实结论**：CASB 的碳感知调度框架 + 真实测量（碳/功耗/质量）是可信的；但"sparse attention 作 bridge"
在当前实现下**省功率但不省每 token 能量**，且 `window` 近邻稀疏找不到可用工作点 ——
**这是一个重要的负结果**，它划出了**该具体稀疏形式**的边界（不是稀疏 attention 的普遍结论）。

---

## 1. Introduction

LLM 推理的运营成本日益由能耗/碳排放主导。已有工作优化 serving 的吞吐/延迟
（Kwon et al., vLLM），或把批任务**时间上**移到低碳窗口（Radovanović et al., 2022）。
但**没有系统在响应电网信号时，动态调整推理的"计算精度"**。

CASB 把这一权衡显式化：**何时用近似注意力（低功耗、轻微质量损失）vs 精确注意力（高保真、高能耗）？**
我们把近似模式称为 *Semantic Bridging*（滑动窗 + KV-cache 驱逐/稀疏），精确模式 *Full Attention*。

**本文以真实测量回答**：
1. 碳感知阈值策略（EMA + 双阈值）在真实 UK 碳强度下的真实减排（Table 1）。
2. 真实 full 质量基线（PPL + MMLU）。
3. **负结果**：稀疏 attention 作 bridge 的真实代价（每 token 能量上升 + window 无可用工作点）。
4. 真实碳强度/功耗测量框架（可复现）。

---

## 2. 问题与方法

### 2.1 目标
每步选择动作 `a_t ∈ {full, bridge}`，最小化 碳×能耗 + 语义质量损失，受延迟 SLO 约束。

### 2.2 CarbonAwarePolicy（真实实现）
- 碳强度 `C(t)` 的 EMA 平滑 + 双阈值 `(th_low, th_high)`，真实 UK 数据分位标定（th_low≈99, th_high≈212）。
- drift budget（bridge 累积信息漂移预算）：bridge 步衰减、full 步恢复（decay 0.02 / recover 0.95，真实消融选定）。
- guardrail：交互请求（TTFT SLO）强制 full，碳策略只对 batch/streaming。

### 2.3 真实回放（`eval/replay_policy.py`）
用真实 UK 碳强度 + 真实 A800 满载功耗驱动 Always-Full / Always-Bridge / CASB / Oracle，
产出真实 gCO2e / 减排% / 切换频率 / Full:Bridge 比例。

---

## 3. 实验设置（全部真实）

| 项 | 值 |
|---|---|
| 硬件 | 单卡 NVIDIA A800 80GB（AutoDL）|
| 模型 | Qwen/Qwen2-7B-Instruct |
| 真实碳强度 | UK 2024 全年 17,537 点（30min，National Grid ESO API）mean=125.1 / max=303；CAISO EPA eGRID 225.6 gCO2/kWh |
| 功耗测量 | nvidia-smi 100ms 采样 + 校准（÷1.023）+ MANIFEST；**负载段** full 189.36W / bridge 181.18W，空闲 46.36W（⚠️ 旧稿此处写「满载 182.23W（校准 178.1W）」，那是被空转样本稀释的全窗均值） |
| 质量 | PPL（wikitext-103）+ MMLU（lm-evaluation-harness 全量）|

---

## 4. 结果

### 4.1 真实 Table 1（UK 碳强度真实 + A800 满载功耗真实）

| policy | gCO2e（int） | vsFull% | bridge% | switches |
|---|---|---|---|---|
| Always-Full | 199,927,486 | 0.00% | 0.0 | 0 |
| Always-Bridge | 131,652,720 | **34.15%** | 100.0 | 0 |
| FixedPeriod-4 | 165,790,508 | **17.07%** | 50.0 | 8,768 |
| **CASB** | 193,765,055 | **3.08%** | 7.9 | 508 |
| Oracle | 185,018,888 | **7.46%** | 40.5 | — |

> 真实结果：真实 UK 碳强度（mean 125.1）+ A800 满载功耗（182W）下测得，CASB 省 3.08%，Always-Bridge 省 34.15%，FixedPeriod-4 省 17.07%，Oracle 省 7.46%（低碳才 bridge，Orac 决策逻辑已修正为 c<=th_low）。

### 4.2 真实 full 质量基线

| 指标 | 值 | 方法 |
|---|---|---|
| full PPL（wikitext-103） | **11.28**（24,756 tokens，实测 11.2829）| 本地 parquet + 绝对路径模型 |
| full MMLU（全量） | hum **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375** | lm-evaluation-harness |

> 另：full MMLU（limit=50）：hum 0.7116 / other 0.7400 / social 0.7354 / stem 0.6379（小样本，供参考）。

### 4.3 DSA-bridge 工程实测（省功率，但不省每 token 能量）

| 配置 | 功耗（校准） | 速度 | perf-per-watt | **每 token 能量** |
|---|---|---|---|---|
| full | ~~178.1W~~ → **189.36W** | 49.9 tok/s | 0.280 | ~~3.5698~~ → **3.7948 J/token** |
| DSA-SDPA（稀疏 mask） | ~~157.5W~~* | 34.8 tok/s | 0.221 | 4.526 J/token |
| **DSA-Triton（融合 kernel）** | ~~158.7W~~ → **181.18W** | **43.5 tok/s** | 0.274 | ~~3.6483~~ → **4.1651 J/token** |

> \* DSA-SDPA 的 157.5W **无原始日志可回溯**（`casb-real/dsa_vs_full.json` 仅本机存在，
> 实例侧不存在），补齐凭据前不得引用。
> 表格中的删除线数字是**全窗均值**，已被同口径的负载段均值取代。

\* DSA-SDPA 的 157.5W 目前**没有原始采集日志支撑**：`measurements_dsa/` 三次采集的
MANIFEST 均为 `load_type: "none"`、`gpu_indices: []`（空载，均值 ~50W），
该数字只出现在本地产出的汇总 JSON 中。**引用前需重测。**

- **DSA-Triton 实测细节**：A800 满载推理两次采样 —— 第 1 次 raw 160.7W / 校准 157.08W；第 2 次 raw 164.07W / 校准 160.38W（均值约 158.7W 校准）。
  原始日志：`casb-real/measurements_dsa_triton/2026-09-09T0650{41,15}Z/power_log.csv` ✅
- **省功率 10.9%**（158.7W vs 178.1W 校准）+ **速度 -12.8%**（43.5 vs 49.9 tok/s）。
- ⚠️ **但每 token 能量反而上升 2.2%**（3.6483 vs 3.5698 J/token）。
  对**固定工作量**，bridge 消耗的总能量**更高**，不是更低 ——
  功率下降来自吞吐下降，不是效率提升。这直接决定了 §4.1 的省碳上限。
- 实现：通过 `attention_interface` 注册（不重写 forward，对齐接口、不 NaN）——解决了 H2O 稀疏 mask
  在 Qwen2/transformers 5.16 上一直 NaN 的问题；用 DSA 项目已验证的 Triton 融合 kernel（FlashAttention 式，跳远块）。

### 4.4 诚实负结果：window 近邻稀疏没有可用的工作点

> **本节已更正（2026-09）。** 此前这里报告「PPL 从 11.28 崩到 **141,978**」并据此断言
> 「窗口化稀疏 attention 对 LLM 语义建模不够」。**那个数字是数值 bug，该断言已撤回。**
> 详见 [`DSA_BASELINE.md`](DSA_BASELINE.md) 顶部的更正说明。

**修正后的真实曲线**（`DSA_BASELINE.md`，max_len=2048，full=**13.4550**）：

| window | DSA PPL | ratio | 是否真省算力 |
|---|---|---|---|
| 128 | 14,629 | 1087× | ❌ 窗口过小仍崩（**边界 bug**，非质量结论）|
| **256** | **32.10** | **2.385×** | ✅ **唯一真正稀疏的工作点** |
| 300 | 13.45 | 1.000× | ❌ 覆盖率≈全连接，**不省算力** |
| 350–512 | 13.45 | 1.000× | ❌ 同上（window=512 还**慢 9%**）|
| 2048 | 13.45 | 1.000× | ❌ window≥Nk，退化为 full |

- **结论**：`window` 近邻稀疏**不存在「既显著省算力又质量无损」的工作点** ——
  window 小到能省算力时质量明显下降（256 → 2.385× PPL），
  window 大到质量无损时覆盖率已≈全连接、不省算力。
- 这是**关于「纯 window 近邻」这一具体稀疏形式**的负结果，
  **不是关于稀疏 attention 的普遍结论**。更聪明的稀疏（H2O 式重 hitter / 路由）
  并未被本实验证否。
- 多模态（DiT）上 DSA 稀疏 cos 仅 **0.5–0.85**（`dit_swap --sweep`），
  同样是"省算力换质量"的权衡。
- 图见 `figures/ppl_frontier.png`（`eval/plot_ppl_frontier.py`，已更新为修正曲线）。

---

## 4.5 Table 1 的功耗假设与复算（重要）

Table 1 由 `eval/replay_policy.py` 产出，其默认 bridge 功耗是**估算值**：

```python
DEFAULT_POWER = {"full": 182.23, "bridge": 120.0,
  "note": "full=182.23W(A800真实满载均值, 含校准); bridge=120W(0.68×full 估算, 待H2O实测)"}
```

而本工作**已经实测**了 bridge 功耗（§4.3，**负载段 181.18W**，不是全窗 158.7W）。

### ⚠️ 以下三行全部已撤回（旧口径）

| full | bridge | Always-Bridge | **CASB** | Oracle |
|---|---|---|---|---|
| 182.23W（全窗） | **120W（估算）** | ~~34.15%~~ | ~~3.08%~~ | ~~7.46%~~ |
| 182.23W（全窗） | 158.7W（全窗） | ~~12.91%~~ | ~~1.17%~~ | ~~2.82%~~ |
| 178.1W（校准，全窗） | 158.7W（全窗） | ~~10.89%~~ | ~~0.98%~~ | ~~2.38%~~ |

**三行都错在三处**：① 用估算的 120W；② 用被空转稀释的全窗均值；
③ 按功率计而非按每 token 能量计（漏掉 12.8% 吞吐惩罚）。
正确口径见本文件顶部：CASB **−0.63%**、Always-Bridge **−9.76%**。

复现：

```bash
# 正确口径（负载段 + 吞吐归一）
python eval/replay_energy_correct.py

# 旧命令（口径错误，保留仅为审计）
# python eval/replay_policy.py --carbon data/carbon/uk_2024_full.csv \
#     --out /tmp/r.csv --power-full 178.1 --power-bridge 158.7
```

**结论**：
1. 论文应报告**实测功耗下的数字**（CASB 0.98–1.17%），而不是估算值下的 3.08%。
2. 更大的问题是**机制**：bridge 每 token 能量比 full **高 2.2%**，
   因此对固定工作量，bridge 本身**不省能量**。CASB 的省碳空间被这个上限压住，
   与调度策略好坏无关。
3. 因此「用降精度换省碳」这条主线在当前实现下**不成立**；
   省碳空间应转向**时间平移**（把同样工作量安排到低碳窗口）——
   该方向的上限远高于此处（见 `eval/deferral_ceiling.py`）。

---

## 5. 相关工作的诚实定位

- **EmbAdvisor / Cache Your Prompt When It's Green**（arXiv 2505.23970）：碳感知 KV-cache 管理，与本工作最接近，须 cite 并划清差异。
- **GAR: Carbon-Aware Routing**（2026）、**CarbConscious**（2025）：碳感知路由/调度，互补。
- **H2O**（Zhang et al., 2023）：桥接基础。

---

## 6. 讨论与未来工作

- **本工作的可信部分**：真实碳强度（UK/CAISO）、真实功耗（A800 100ms+校准，含 MANIFEST）、
  真实质量基线（PPL+MMLU）、DSA-Triton 省功率实测、以及修正后的诚实负结果
  （window 近邻无可用工作点）。
- **必须更正的部分（已在本文档 §4.3–4.5 落实）**：
  Table 1 使用**估算**的 bridge 功耗（120W）；实测下 CASB 省碳为 0.98–1.17%，不是 3.08%。
  此前报告的「PPL 崩到 141,978」是**数值 bug**，相关断言已撤回。
- **未完成/待验证**：bridge 质量（window 无甜点，需更聪明的稀疏）；
  DSA-SDPA 的 157.5W 无原始日志、需重测；France 碳（需凭据）；多模态 DiT 的 FID。
- **未来工作**：① 转向**时间平移**（当前最有价值的省碳方向，见 `eval/deferral_ceiling.py`）；
  ② 更聪明的稀疏（H2O 式重 hitter / 路由），而非纯 window 近邻；
  ③ 接入 vLLM 真 serving。

---

## 结论

CASB 提供了**碳感知 LLM 推理调度**的完整框架与**真实测量**。经更正后的核心结论是：

1. **调度框架与测量基础设施可信**：真实 UK 碳强度（17,537 点）、A800 实测功耗
   （**负载段** full 189.36W / bridge 181.18W / 空闲 46.36W，含 100ms 采样契约与
   MANIFEST；⚠️ 此处原写「满载 182.23W / 校准 178.1W」，那是被空转样本稀释的
   全窗均值，已更正）、真实质量基线（PPL 11.28 / MMLU 0.699–0.778）。
2. **「降精度换省碳」在当前实现下不成立**：DSA-bridge 每 token 能量比 full **高 9.8%**；
   用实测功耗重算，CASB 省碳仅 **0.98–1.17%**（不是先前报告的 3.08%）。
3. **window 近邻稀疏没有可用工作点**：window=256 质量 2.385×、window≥300 不省算力。
   这是**关于该具体稀疏形式**的负结果，不是稀疏 attention 的普遍结论。
4. **省碳空间在时间平移**：24 小时弹性预算可达平均 ~35% 节约
   （`eval/deferral_ceiling.py`），比 bridge 路线高约 30 倍，且不需要新 kernel。

本工作以**真实、可复现、诚实**为底线——包括撤回一个曾被当作科学发现的数值 bug。

---

## 附录：真实数据来源

- `data/carbon/uk_2024_full.csv`（UK 17,537 点，真实）
- `data/carbon/caiso_egrid_CAMX.csv`（CAISO eGRID 225.6，真实）
- `data/measurements/*`（A800 100ms 功耗 + 校准 + MANIFEST，真实）
- `data/eval/*`（PPL 11.28 + 全量 MMLU，真实）
- `eval/summary.py`（一键打印全部真实数字）
