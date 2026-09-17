# Reproducibility & Real-Data Status

> 本文档记录本仓库的**真实数据来源与诚实边界**：每一处数字都标注了
> 真实 / 待测 / 需凭据，**绝不伪造**。
>
> **口径纪律。** 所有数字以 `eval/canonical.py` 为**单一事实来源**，并由
> `tests/test_canonical.py` 从原始功耗日志重算校验。同一批数字此前被手抄在
> `README.md`、`eval/summary.py` 等多处，口径修正只改一两处就互相矛盾
> （README 说 full = 178.1 W，回放脚本说 189.36 W，两者都自称实测）；
> 现在只允许从 canonical 取值。
>
> **`+3.08%` 及其同族数字已全部撤回**，不要引用；完整复盘见 `PAPER.md` §6。

## 1. 真实碳强度

| 区域 | 数据来源 | 粒度 | 统计 | 状态 |
|---|---|---|---|---|
| **UK** | National Grid ESO Carbon Intensity API（`scripts/fetch_carbon.py --source uk`）| 30 min | 17,537 点；**min 14 / max 303 / mean 125.1 / std 59.9** | ✅ 真实时序 |
| **CAISO** | EPA eGRID 2022（`--source egrid`，子区 CAMX）| 年度常量 | **225.6 gCO₂/kWh** | ✅ 真实（年度/区域均值）|
| **RTE/France** | electricitymaps（需 key）/ RTE portal（需 token）| — | — | ⚠️ 需凭据，未纳入 |

> 真实 UK 2024 均值 **125.1**，CAISO 年度 **225.6**（本工作实测，如实呈现）。

## 2. 真实离线回放（负载段校正 + 吞吐归一）

`eval/replay_energy_correct.py`，真实 UK 碳曲线驱动 CASB 系列策略：

| policy | 旧称（已撤回） | **修正后** |
|---|---|---|
| Always-Full | 0.00% | 0.00% |
| Always-Bridge | +34.15% | **−9.76%** |
| CASB | +3.08% | **−0.63%** |
| Oracle | +7.46% | −4.48% |
| FixedPeriod-4 | +17.07% | **−4.54%** |

> **符号翻转**：所有用 bridge 的策略都比 Always-Full 更差。三重误差叠加
> （估算功耗 + 占空比差异 + 缺吞吐归一），详见 `PAPER.md` §6.1–6.4。
> 更根本的是：该实验在低负载单实例上跑，**99% 的碳是空闲基线**，而精度切换
> 碰不到空闲基线（`LEVER_AUDIT.md` §E 的 σ 框架）。

## 3. 真实质量评测（full 已实测；bridge 线已撤回）

**full 质量（A800 实测，Qwen/Qwen2-7B-Instruct）**

| 指标 | 值 | 方法 |
|---|---|---|
| full PPL (wikitext-103) | **11.28**（24,756 tokens）| 本地 parquet + 绝对路径模型 |
| full MMLU（全量）| humanities **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375** | lm-evaluation-harness |
| full MMLU (limit=50) | humanities 0.7116 / other 0.7400 / social 0.7354 / stem 0.6379 | lm-evaluation-harness |

> 这些是论文里 full 质量基线的**真实可复现**来源。
>
> **bridge 质量：诚实标注「待测」。** H2O 稀疏 attention 在 Qwen2 / transformers 5.16 上
> 多轮实测 NaN（本机无 Qwen 环境可复现），**为避免假 PPL 已禁止运行**
> （`_ppl_bridge` 拒绝并提示改用 lm-eval）。真正可测的路径是 lm-evaluation-harness
> 加一个**真正可加载的 bridge 模型**。

## 4. Pareto（骨架已出，待真实 quality_loss）

- gCO₂e 轴：**真实**（来自回放）
- quality_loss 轴：已测点真实；未测标 `TBD`（`eval/plot_pareto.py` **不编造数值**）

## 5. DSA-bridge 每 token 能量（负载段校正口径）

CASB 的 bridge 改用 **DSA 稀疏 attention**（通过 `attention_interface` 注册，
不重写 Qwen2 forward，对齐接口、不 NaN）。但它的每 token 能量**高于** full——
这正是「精度切换不省碳」这条负结果的实测依据：

`eval/audit_power_loadphase.py`：full 负载占比 91%、DSA-Triton 83%，
全窗均值被空转样本稀释且两者不可比，故只用**负载段均值**：

| 配置 | 负载 W（校准） | tok/s | **J/token** |
|---|---|---|---|
| full | **189.36** | 49.9 | **3.7948** |
| DSA-Triton | **181.18** | 43.5 | **4.1651** |

- **功率差只有 4.3%**（不是 10.9%）——「省电 10.9%」是**占空比差异**。
- **速度慢 12.8%**（43.5 vs 49.9 tok/s），吞吐惩罚必须计入。
- **因此 DSA-Triton 每 token 多耗 9.8% 能量。** perf-per-watt 之名具有误导性：
  它按功率算，不按能量算。
- 数据来源：`casb-real/power_log_load.csv` +
  `casb-real/measurements_dsa_triton/2026-09-09T065715Z/power_log.csv`
  （两份原始日志都在库内，`tests/test_canonical.py` 逐点重算）。

## 6. 参数消融（真实碳强度驱动）

`eval/ablation.py` 用真实 UK 碳强度扫描三个维度，产出减排% / 切换频率 / bridge 比例；
perplexity_gap 标「待测」（需 A800）。

> ⚠️ 本节的减排% 用**旧口径**（功率而非每 token 能量），**绝对量级不可引用**。
> 保留的价值在于**趋势方向**：drift recover 越大减排越少、EMA α 存在权衡，
> 这些方向在正确口径下不变。按 `PAPER.md` §6 的结论，正确口径下这些减排
> **都应变为负值或接近零**。
>
> 可引用的是**决策层面**的产物（不受功耗口径影响）：切换频率与 bridge 比例。

## 7. 剩余的两个真实外部依赖

| 依赖 | 用途 | 需要什么 |
|---|---|---|
| **物理 A800** | 跑 `scripts/run_casb_full.sh` → 真实 power_log(100 ms) + 真实 bridge PPT + lm-eval 分数 | SSH 访问 / 或跑完发 `data/results/*.csv` + `data/eval/*.json` |
| **France 碳强度凭据** | electricitymaps key 或 RTE token → 补第三区真实数据 | 给 key/token |

## 8. 一键复现（A800）

```bash
# 真实碳数据（UK 需网络；CAISO 用已下载 eGRID）
python scripts/fetch_carbon.py --source uk --year 2024
python scripts/fetch_carbon.py --source egrid --subregion CAMX

# A800 真机全流程：采集功耗 → 回放 → Pareto → Table 1
bash scripts/run_casb_full.sh
```

> 复现契约：所有采集带 MANIFEST/校准（÷1.023）、100 ms / 30 min 对齐、
> `.gitignore` 白名单守护 measurements/carbon 证据（由
> `tests/test_gitignore_contract.py` 守卫）。
>
> **环境指纹（2026-10 新增）**：每份采集还带 `ENV.json`，并在 `MANIFEST.environment`
> 里留下 `env_hash` / `q_hash` / `state_hash`（`casb/measurement/env.py`）。
> 覆盖 ECC 开关、**L2 cache 大小**、GPU 的 **NUMA 挂点**、VBIOS、板号/料号、PDI、
> Inforom/ECC 对象版本、PCIe 链路、最大时钟、功率上下限、MIG/persistence、
> CPU 型号与微码、NUMA 切分、driver/CUDA/torch 版本。
> 理由：**同型号 ≠ 同环境** —— 两张 A800 采的 CSV 对不上时，先比指纹再谈复现；
> `python -m casb.measurement.env --diff a/ENV.json b/ENV.json` 会逐字段指出差异。
> A800 实测真值举例：ECC `Disabled`、L2 **40.0 MiB**（只能从 CUDA 拿，nvidia-smi 给 `N/A`）、
> GPU 在 **NUMA node 0**、PCIe **gen4 x16**、SM 108 / CC 8.0。
