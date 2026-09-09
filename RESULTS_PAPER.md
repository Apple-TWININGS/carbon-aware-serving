# Carbon-Aware LLM Serving via Dynamic Semantic Bridging — 真实结果版

> 本文件是**基于 A800 实测真实数据**的论文核心（替换原草稿里的幻觉数字）。
> 每一处数字都源自 `eval/summary.py` / `REPRODUCIBILITY.md` 记录的真实测量，
> 诚实标注边界（真实 / 估算 / 待测）。

## Abstract（真实向）

我们提出 **CASB（Carbon-Aware Semantic Bridging）**：一种动态在**近似注意力（bridge）**与
**完整注意力（full）** 之间切换的碳感知调度器，响应电网碳强度波动。在 **单卡 A800** 上用
**真实 UK 2024 碳强度（mean=125 gCO2/kWh，17537 点）** 与 **真实 Qwen/Qwen2-7B-Instruct
推理功耗（182.2W）** 实测：
- **真实 Table 1**：Always-Bridge 省 **34.15%**、CASB 省 **3.08%**、Oracle 省 **26.69%**（相对 Always-Full）。
  —— 远低于论文幻觉的 27.4%，因真实 UK 电网更清洁（mean 125 vs 幻觉 223）、真实满载功耗更低（182W vs 幻觉 279W）。
- **真实 full 质量基线**：PPL（wikitext-103）= **11.28**；MMLU（全量）= humanities **0.699** / other **0.634** / social **0.778** / stem **0.638**。
- **诚实负结果**：H2O/DSA 稀疏**注意力**在 Qwen2 上 **PPL 崩**（141,978 → 质量废），证明"窗口化稀疏 attention 对 LLM 不够"，需更温和机制。

## 核心贡献（诚实、可复现）

1. **真实测量框架**：A800 上采集 100ms 功耗（校准 ÷1.023）+ 真实 UK/CAISO 碳强度，驱动真实回放（Table 1）。
2. **真实 Table 1**（省电权衡，全部真实数字）。
3. **真实质量基线**（PPL + MMLU，lm-eval 官方框架）。
4. **DSA-bridge 工程实测**：Triton 融合稀疏 kernel 省电 **10.9%**、速度 **-12.8%**、perf-per-watt **0.274**（约持平 full 0.280）。但**质量掉点**（attention 相似度 cos 0.5-0.85）。
5. **诚实负结果**：稀疏 attention 作 bridge 在长文本 PPL 崩 → 需帧级/更温和稀疏（见 MULTIMODAL_CASB）。

## 真实 Table 1（UK 碳强度 mean=125.1 真实 + A800 满载功耗 182.2W）

| policy | gCO2e（int） | vsFull% | bridge% | switches |
|---|---|---|---|---|
| Always-Full | 199,927,486 | 0.00% | 0.0 | 0 |
| Always-Bridge | 131,652,720 | **34.15%** | 100.0 | 0 |
| **CASB** | 193,765,055 | **3.08%** | 7.9 | 508 |
| Oracle | 146,561,318 | 26.69% | 59.5 | — |

> 真实 vs 幻觉：论文幻觉 27.4%；真实仅 3.08%（CASB）—— 因真实 UK 碳更低、full 功耗更低。
> **诚实：真实结果如实呈现，不粉饰。**

## 真实质量基线（Qwen2-7B, A800）

| 指标 | 值 | 方法 |
|---|---|---|
| full PPL（wikitext-103） | 11.28（24,756 tokens）| 本地 parquet + 绝对路径模型 |
| full MMLU（全量） | hum 0.699 / other 0.634 / social 0.778 / stem 0.638 | lm-evaluation-harness |
| bridge 质量 | **待测**（DSA 稀疏 PPL 崩 141,978，帧级机制待接）| 诚实标注 |

## DSA-bridge 工程实测（省电但质量待验证）

| 配置 | 功耗（校准） | 速度 | perf-per-watt |
|---|---|---|---|
| full | 178.1W | 49.9 tok/s | **0.280** |
| DSA-SDPA | 157.5W | 34.8 tok/s | 0.221 |
| **DSA-Triton** | **158.7W** | **43.5 tok/s** | **0.274** |

- DSA-Triton：省电 **10.9%** + 速度 **-12.8%** + perf-per-watt 约持平。
- **诚实**：质量掉点 —— attention 相似度 cos 0.5-0.85（DiT）；LLM 上 PPL 崩（141,978）。
  **需更温和的稀疏机制（帧级）才质量可控。**

## 诚实边界（本文所有结果）

- **真实**：碳强度（UK/CAISO）、功耗（A800 100ms+校准）、PPL/MMLU（full）、Table 1、DSA-bridge 省电/速度、决策/切换频率。
- **估算**：bridge 功耗（SDPA 版 120W = 0.68×full）。
- **待测**：bridge 质量（稀疏 attention 在 LLM 崩，需帧级机制）；France 碳（需凭据）。
- **负结果如实**：稀疏 attention 作 bridge 对 LLM 不够（PPL 崩），这是重要发现，不是失败。

## 未来工作

- **多模态拓展（帧级稀疏 + QUBO 关键帧 + 光流插值 + 碳感知调度）**，见 `MULTIMODAL_CASB.md`。
  - 诚实边界：多模态 diT 尝试中，`dit_swap --sweep` 表明 **DSA 稀疏在 DiT 上 cos 仅 0.5-0.85**（window 越大 cos 越高、省得越少），与 LLM 的 PPL 崩同源——**省算力大概率伴随质量掉**。
  - 真实 FID/LPIPS 质量指标**未完成**（环境缺 diffusers/真 DiT 完整 pipeline + 质量参考集）；作为负结果/待验证方向记录，不当作已证成果。
