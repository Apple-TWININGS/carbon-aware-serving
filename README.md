# carbon-aware-serving (CASB)

碳感知 LLM 推理调度：利用电网碳强度波动，动态在 **Full Attention** 与 **近似 bridge** 之间切换，
在用户感知不崩的前提下最大化绿色算力。全部结果基于 **A800 真机实测**，真实可复现。

## 为什么值得看（真实结果）
- **真实 Table 1**（UK 真实碳强度 mean=125 + A800 真实满载功耗 182.2W）：
  Always-Bridge 省 **34.15%**、FixedPeriod-4 省 **17.07%**、CASB 省 **3.08%**、Oracle 省 **7.46%**（相对 Always-Full）。
  ⚠️ **该表使用 bridge 功耗 = 120W（估算值，0.68×full），不是实测。** 用本仓库**实测**的
  DSA-Triton 功耗 158.7W 重算：**CASB 省碳降为 1.17%**（full 用校准值 178.1W 时 **0.98%**），
  Always-Bridge 降为 **12.91%**。原始命令与复算见 `eval/replay_policy.py --power-bridge`。
- **真实 full 质量基线**：PPL（wikitext-103）= **11.28**；全量 MMLU = humanities **0.699** / other **0.634** / social **0.778** / stem **0.638**。
- **DSA-bridge 工程实测**：省电 **10.9%** + 速度 **-12.8%** + perf-per-watt **0.274**（约持平 full 0.280）。
  ⚠️ 换算成**每 token 能量**：full **3.5698 J/token**，DSA-Triton **3.6483 J/token** ——
  **bridge 每 token 多耗 2.2% 能量**。「省电」来自吞吐下降，不是每单位工作更省。
- **诚实负结果（已更正）**：`window` 近邻稀疏**没有可用的工作点** ——
  window=256 是唯一真正稀疏点，但 PPL 从 **13.45 升到 32.10（2.385×）**；
  window≥300 覆盖率≈全连接、**不省算力**，window=512 还因 mask 开销**慢 9%**。
  > **更正**：此处此前写的是「PPL 崩到 141,978，证明窗口化稀疏 attention 对 LLM
  > 语义建模不够」。**那个数字是数值 bug（logits 含 NaN/Inf），该断言已撤回。**
  > 完整说明见 [`DSA_BASELINE.md`](DSA_BASELINE.md) 顶部。

> 完整论文与全部真实数字见 [`RESULTS_PAPER.md`](RESULTS_PAPER.md) 与 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)。

## 目录
- `casb/`          **核心**：policy / bridging / 电网信号 / 能耗计量 / guardrail
- `physics/hmmp/`  HMMP 宇宙学 N 体模拟（质量守恒校验工具）
- `eval/`          真实回放 / 质量评测 / Table 1 / Pareto / summary（一键打印真实数字）
- `scripts/`        数据采集 / 碳强度下载 / 一键真机实验（`run_casb_full.sh`）
- `tests/`          回归测试

## 快速验证
    pytest tests/ -q
    python eval/summary.py        # 一键打印全部真实数字

## 诚实边界
- **真实**：碳强度（UK/CAISO）、功耗（A800 100ms+校准）、PPL/MMLU、Table 1、DSA-bridge 省电/速度、决策频率。
- **估算**：bridge 功耗（120W = 0.68×full）。
- **待测**：bridge 质量（稀疏 attention 在 LLM 崩,需更温和机制）；France 碳（需凭据）。
- **绝不伪造**：负结果（稀疏 PPL 崩）如实呈现，不粉饰。

## 复现
见 [`RUN_ON_A800.md`](RUN_ON_A800.md)（A800 真机步骤）与 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)（数据来源清单）。
