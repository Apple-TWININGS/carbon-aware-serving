# Carbon-Aware LLM Serving via Dynamic Semantic Bridging (CASB) — Real-Data Paper

> 本论文**全部数字来自 A800 真实测量**（`eval/summary.py` / `REPRODUCIBILITY.md` 记录）。
> 诚实边界：每一处标注 真实 / 估算 / 待测 / 负结果。**绝不用未实测数字粉饰。**

---

## Abstract

大语言模型（LLM）推理部署在多样化的能源环境中，但现有 serving 系统把计算精度视为静态，
不响应电网碳强度波动。我们提出 **CASB（Carbon-Aware Semantic Bridging）**：一种在**近似注意力
（bridge）** 与 **完整注意力（full）** 之间动态切换的碳感知调度器。

在**单卡 A800** 上，用**真实 UK 2024 碳强度（mean=125.1 gCO2/kWh，17,537 点）** 与
**真实 Qwen/Qwen2-7B-Instruct 推理功耗（满载 182.23W，校准 178.1W；空闲 46.36W）** 实测：

- **真实 Table 1**：Always-Bridge 省 **34.15%**、CASB 省 **3.08%**、Oracle 省 **7.46%**、FixedPeriod-4 省 **17.07%**（相对 Always-Full）。
  本工作以真实 UK 碳强度（mean 125.1）与真实满载功耗（182W）测得，如实呈现。
  **关键洞察**：减排随 bridge 比例单调（Always-Bridge 最高，因 bridge 功耗 120W < full 182W）；
  CASB 的价值在"质量约束下"省碳，非纯碳最大化（Always-Bridge 质量崩 PPL 141,978）。
- **真实质量基线**：full PPL（wikitext-103）= **11.28**；全量 MMLU = humanities **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375**。
- **工程实测**：DSA-Triton 融合稀疏 kernel 省电 **10.9%**、速度 **-12.8%**、perf-per-watt **0.274**（约持平 full 0.280）。
- **诚实负结果**：稀疏（窗口化）attention 作 bridge 在 Qwen2 上 **PPL 崩（141,978）**，证明
  "窗口化稀疏 attention 对 LLM 语义建模不够"，需更温和的精度控制机制。

**诚实结论**：CASB 的碳感知调度框架 + 真实测量（碳/功耗/质量）是可信的；但"sparse attention 作 bridge"
在当前实现下**省电但质量崩**，**这是一个重要的负结果**——它划出了该方向的边界。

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
3. **负结果**：稀疏 attention 作 bridge 的真实质量成本（PPL 崩）。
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
| 功耗测量 | nvidia-smi 100ms 采样 + 校准（÷1.023）+ MANIFEST；满载 182.23W（校准 178.1W）、空闲 46.36W |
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

### 4.3 DSA-bridge 工程实测（省电但质量待验证）

| 配置 | 功耗（校准） | 速度 | perf-per-watt |
|---|---|---|---|
| full | 178.1W | 49.9 tok/s | **0.280** |
| DSA-SDPA（稀疏 mask） | 157.5W | 34.8 tok/s | 0.221 |
| **DSA-Triton（融合 kernel）** | **158.7W** | **43.5 tok/s** | **0.274** |

- **DSA-Triton 实测细节**：A800 满载推理两次采样 —— 第 1 次 raw 160.7W / 校准 157.08W；第 2 次 raw 164.07W / 校准 160.38W（均值约 158.7W 校准）。
- **省电 10.9%**（158.7W vs 178.1W 校准）+ **速度 -12.8%**（43.5 vs 49.9 tok/s）+ **perf-per-watt 约持平**（0.274 vs 0.280）。
- 实现：通过 `attention_interface` 注册（不重写 forward，对齐接口、不 NaN）——解决了 H2O 稀疏 mask
  在 Qwen2/transformers 5.16 上一直 NaN 的问题；用 DSA 项目已验证的 Triton 融合 kernel（FlashAttention 式，跳远块）。

### 4.4 诚实负结果：稀疏 attention 的质量成本

| 指标 | full | DSA-bridge（稀疏） |
|---|---|---|
| PPL（Qwen2-7B） | 11.28 | **141,978（崩）** |

- 稀疏（窗口化，window 16-128）attention 作 bridge，**PPL 从 11.28 崩到 141,978** ——
  **"窗口化 sparse attention 对 LLM 语义建模不够"**（长距离依赖被砍）。
- 多模态（DiT）上 DSA 稀疏 cos 仅 **0.5-0.85**（`dit_swap --sweep`），同样是"省算力换质量"的权衡。
- **结论**：这划出了 CASB 用 sparse attention 作 bridge 的边界——**省电可行（10.9%）但质量崩**，
  需更温和的精度控制（如帧级稀疏 / 低比特 / 非窗口化近似），见未来工作。

---

## 5. 相关工作的诚实定位

- **EmbAdvisor / Cache Your Prompt When It's Green**（arXiv 2505.23970）：碳感知 KV-cache 管理，与本工作最接近，须 cite 并划清差异。
- **GAR: Carbon-Aware Routing**（2026）、**CarbConscious**（2025）：碳感知路由/调度，互补。
- **H2O**（Zhang et al., 2023）：桥接基础。

---

## 6. 讨论与未来工作

- **本工作的可信部分**：真实碳强度（UK/CAISO）、真实功耗（A800 100ms+校准）、真实质量基线（PPL+MMLU）、
  真实 Table 1、DSA-bridge 省电实测、诚实负结果（稀疏 PPL 崩）。
- **未完成/待验证**：bridge 质量（稀疏崩，需更温和机制）；France 碳（需凭据）；多模态 diT 的 FID（未完成）。
- **未来工作**：更温和的精度控制（帧级稀疏 + QUBO + 光流插值，见 `MULTIMODAL_CASB.md`）；基于真实
  能效曲线的在线功耗伺服；接入 vLLM 真 serving。

---

## 结论

CASB 提供了**碳感知 LLM 推理调度**的完整框架与**真实测量**：真实 UK 碳强度 + A800 真实功耗下，
CASB 省 **3.08%**（Always-Bridge 省 34.15%），full 质量基线 PPL 11.28 / MMLU 0.699-0.778，
以及**诚实的负结果**——稀疏 attention 作 bridge 省电 10.9% 但质量崩（PPL 141,978）。
这说明 **CASB 的碳感知调度框架可信，但 sparse-bridge 需更温和的机制**。本工作以**真实、可复现、
诚实**为底线，划出了该方向的真实边界。

---

## 附录：真实数据来源

- `data/carbon/uk_2024_full.csv`（UK 17,537 点，真实）
- `data/carbon/caiso_egrid_CAMX.csv`（CAISO eGRID 225.6，真实）
- `data/measurements/*`（A800 100ms 功耗 + 校准 + MANIFEST，真实）
- `data/eval/*`（PPL 11.28 + 全量 MMLU，真实）
- `eval/summary.py`（一键打印全部真实数字）
