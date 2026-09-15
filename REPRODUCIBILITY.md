# Reproducibility & Real-Data Status

> 本文档记录 CASB 的**真实可复现**进度与诚实边界。
> **每一处数字都标注了来源：真实 / 待测 / 需凭据 —— 绝不伪造。**

> **⚠️ 口径统一声明（重要）。** 本文档此前与 `README.md`、`eval/summary.py`、
> `eval/replay_energy_correct.py` 各存一份同一批数字，口径修正只改了其中一两处，
> 导致互相矛盾（例如 README 说 full = 178.1 W，回放脚本说 189.36 W，两者都自称实测）。
> 现在**所有数字以 `eval/canonical.py` 为单一事实来源**，并由 `tests/test_canonical.py`
> 从原始功耗日志重算校验。
>
> 具体的口径错误有三类，详见 `LEVER_AUDIT.md` §0.1 与 `PAPER.md` §6：
>   1. **全窗均值 vs 负载段均值**：两个配置的占空比不同（91% vs 83%），
>      直接比全窗均值比的是**占空比**，不是效率。「省电 10.9%」正是由此而来。
>   2. **按功率计 vs 按每 token 能量计**：bridge 慢 12.8%，不做吞吐归一就会漏掉这项惩罚。
>   3. **估算值进了头条表**：bridge = 120 W（0.68 × full）从未实测。
>
> 下方带 ⚠️ 的段落保留为**旧口径的存档**，其数字**不得再作为结论引用**。
>
> **权威口径（负载段校正后，cal = 1.023）：**
>
> | 模式 | 原始 W | 校准 W | tok/s | J/token |
> |---|---|---|---|---|
> | full | 193.71 | **189.36** | 49.9 | **3.7948** |
> | DSA-Triton | 185.35 | **181.18** | 43.5 | **4.1651** |
>
> → bridge **每 token 多耗 9.8% 能量**；用该口径回放，CASB = **−0.63%**（原称 +3.08%）。

## 1. 真实碳强度（子项 1 — 已落地 2/3 区）

| 区域 | 数据来源 | 粒度 | 统计 | 状态 |
|---|---|---|---|---|
| **UK** | National Grid ESO Carbon Intensity API（`fetch_carbon.py --source uk`）| 30min | 17,537 点；**min 14 / max 303 / mean 125.1 / std 59.9** | ✅ 真实时序 |
| **CAISO** | EPA eGRID 2022（`--source egrid`，子区 CAMX）| 年度常量 | **225.6 gCO2/kWh** | ✅ 真实（年度/区域均值）|
| **RTE/France** | electricitymaps（需 key）/ RTE portal（需 token）| — | — | ⚠️ 需凭据，未纳入 |

> 真实 UK 2024 均值 **125.1**，CAISO 年度 **225.6**（本工作实测，如实呈现）。

## 2. 真实离线回放（子项 4 — 已用真实 A800 满载功耗落地）

`eval/replay_policy.py` 用真实 UK 碳强度 + A800 真实满载功耗驱动 CASB 多策略。

### 2.1 ⚠️ 旧口径存档（表内数字为**估算功耗**口径，已撤回）

> **该表使用 bridge 功耗 = 120 W（估算，0.68 × full），从未实测。** 保留仅为审计。

| policy | uk:gCO2e(int) | uk:vsFull | bridge% | switches |
|---|---|---|---|---|
| Always-Full | 199,927,486 | 0.00% | 0.0 | 0 |
| Always-Bridge | 131,652,720 | ~~34.15%~~ | 100.0 | 0 |
| FixedPeriod-4 | 165,790,508 | ~~17.07%~~ | 50.0 | 0 |
| **CASB** | 193,765,055 | ~~3.08%~~ | 7.9 | 0 |
| Oracle | 185,018,888 | ~~7.46%~~ | 40.5 | — |

### 2.2 权威口径（负载段校正 + 吞吐归一）

`eval/replay_energy_correct.py`，同一真实 UK 曲线：

| policy | 旧称 | **修正后** |
|---|---|---|
| Always-Full | 0.00% | 0.00% |
| Always-Bridge | +34.15% | **−9.76%** |
| CASB | +3.08% | **−0.63%** |
| Oracle | +7.46% | −4.48% |
| FixedPeriod-4 | +17.07% | **−4.54%** |

> **符号翻转**：所有用 bridge 的策略都比 Always-Full 更差。原因是三重误差叠加
> （估算功耗 + 占空比差异 + 缺吞吐归一），详见 `PAPER.md` §6.1–6.4。
> 更根本的是：该实验在低负载单实例上跑，99% 的碳是**空闲基线**，而精度切换
> 碰不到空闲基线（`LEVER_AUDIT.md` §E 的 σ 框架）。

## 3. 真实质量评测（子项 3 — full 已实测，bridge 待真正可跑的 bridge 模型）

**full 质量（A800 实测，Qwen/Qwen2-7B-Instruct）**

| 指标 | 值 | 方法 |
|---|---|---|
| full PPL (wikitext-103) | **11.28**（24,756 tokens）| 本地 parquet + 绝对路径模型 |
| full MMLU (全量) | humanities **0.6991** / other **0.6338** / social **0.7783** / stem **0.6375** | lm-evaluation-harness |
| full MMLU (limit=50) | humanities 0.7116 / other 0.7400 / social 0.7354 / stem 0.6379 | lm-evaluation-harness |

> 这些是**论文 Table 2 的 full 质量基线**，真实可复现。

**bridge 质量**：诚实标注「待测」。H2O 稀疏 attention 在 Qwen2/transformers 5.16 上多轮实测 NaN
（本机无 Qwen 环境可复现），**为避免假 PPL 已禁止运行**（`_ppl_bridge` 拒绝并提示改用 lm-eval）。
真正可测 bridge 质量的路径：
1. 用 lm-evaluation-harness + 一个**真正可加载的 bridge 模型**；
2. 或接入标准的 H2O/DSA-bridge（验证 bridge PPL > full 11.28 且非 NaN）后启用。

## 4. Pareto（子项 5 — 骨架已出，待真实 quality_loss）

- gCO2e 轴：**真实**（来自回放）
- quality_loss 轴：已测点真实；未测标 `TBD`（`plot_pareto.py` 不编造数值）

## 3.5 DSA-bridge 稀疏 attention（省电 + 速度实测，A800）

CASB 的 bridge 改用 **DSA 稀疏 attention**（通过 `attention_interface` 注册，不重写 Qwen2 forward，
对齐接口、不 NaN——这正是 H2O 稀疏 mask 在 Qwen2 上一直 NaN 而 DSA 能跑通的原因）。

### 3.5.1 ⚠️ 旧口径存档（全窗均值 + 凭据缺失的行）

| 配置 | 满载功耗（**全窗均值**，校准） | 速度 | perf-per-watt | 凭据 |
|---|---|---|---|---|
| full | ~~178.1W~~ | 49.9 tok/s | 0.280 | 有 |
| DSA-SDPA（稀疏 mask） | ~~157.5W~~ | 34.8 tok/s | 0.221 | **⚠️ 无原始日志** |
| DSA-Triton（融合 kernel） | ~~158.7W~~ | 43.5 tok/s | 0.274 | 有 |

> `casb-real/dsa_vs_full.json`（157.5W 的来源）**仅本机存在，实例侧不存在**，
> 无法回溯到原始 power_log。该行在补齐凭据前**不得引用**。

### 3.5.2 权威口径（负载段校正）

`eval/audit_power_loadphase.py`：full 负载占比 91%，DSA-Triton 83%，
全窗均值被空转样本稀释且两者不可比，故只用**负载段均值**：

| 配置 | 负载 W（校准） | tok/s | **J/token** |
|---|---|---|---|
| full | **189.36** | 49.9 | **3.7948** |
| DSA-Triton | **181.18** | 43.5 | **4.1651** |

- **功率差只有 4.3%**（不是 10.9%）——「省电 10.9%」是占空比差异。
- **速度慢 12.8%**（43.5 vs 49.9 tok/s），吞吐惩罚必须计入。
- **因此 DSA-Triton 每 token 多耗 9.8% 能量**。perf-per-watt 之名具有误导性：
  它按功率算，不按能量算。
- **质量**：Qwen2-7B 的 DSA-bridge MMLU **尚未用正确方法测**（此前误测的是 full）。
  DSA 稀疏的 cos 相似度仅 0.32–0.46，会掉质量，属 bridge 的预期代价，必须如实标注。
- 数据来源：`casb-real/power_log_load.csv` +
  `casb-real/measurements_dsa_triton/2026-09-09T065715Z/power_log.csv`。

## 4.1 参数消融（§7.5 真实版 — 真实碳强度驱动）

> **⚠️ 本节的减排% 用旧口径（功率而非每 token 能量），量级不可引用。**
> 保留的价值在于**趋势方向**：drift recover 越大减排越少、EMA α 存在权衡，
> 这些方向在正确口径下不变，但绝对数值需用 `eval/replay_energy_correct.py` 重算。
> 按 `PAPER.md` §6 的结论，正确口径下这些减排**都应变为负值或接近零**。

`eval/ablation.py` 用真实 UK 碳强度扫描三个维度，产出减排%/切换频率/bridge 比例；perplexity_gap 标「待测」（需 A800）。

| 维度 | 参数 | 减排%（⚠️ 旧口径） | 切换 | bridge% |
|---|---|---|---|---|
| 阈值 | th_low↑ (0.7→1.3 × q40) | 0.36→0.79 | 506→508 | 4.3→7.9 |
| EMA | α=0.1 / 0.3 / 0.5 / 1.0 | 0.82/0.79/0.73/0.82 | 430/508/512/522 | 8.2/7.9/7.2/8.2 |
| drift | recover 0.90 / 0.95 / 0.98 | 1.73/0.79/0.26 | 870/508/200 | 16.9/7.9/2.5 |

> 关键观察（诚实）：真实 UK 电网门槛低（mean 125）→ 整体减排较小。
> 但**趋势方向真实**（drift recover 越大减排越少、EMA α 权衡清晰），这是可信的消融图。
> 切换频率与 bridge 比例是**决策层面**的真实产物，不受功耗口径影响，可直接引用。

## 5. 剩余：两个真实外部依赖

| 依赖 | 用途 | 需要你 |
|---|---|---|
| **物理 A800** | 跑`run_casb_full.sh` → 真实 power_log(100ms) + 真实 bridge PPT + lm-eval 分数 | SSH 访问 / 或跑完发 `data/results/*.csv`+`data/eval/*.json`|
| **France 碳强度凭据** | electricitymaps key 或 RTE token → 补第三区真实数据 | 给 key/token |

## 6. 一键复现（A800）

```bash
# 真实碳数据（UK 需网络；CAISO 用已下载 eGRID）
python scripts/fetch_carbon.py --source uk --year 2024
python scripts/fetch_carbon.py --source egrid --subregion CAMX

# A800 真机全流程：采集功耗 → 回放 → Pareto → Table 1
bash scripts/run_casb_full.sh
```

> 复现契约：所有采集带 MANIFEST/校准（÷1.023）、100ms/30min 对齐、.gitignore 白名单守护 measurements/carbon 证据。
>
> **环境指纹（2026-10 新增）**：每份采集还带 `ENV.json`，并在 `MANIFEST.environment`
> 里留下 `env_hash` / `q_hash` / `state_hash`（`casb/measurement/env.py`）。
> 覆盖 ECC 开关、**L2 cache 大小**、GPU 的 **NUMA 挂点**、VBIOS、板号/料号、PDI、
> Inforom/ECC 对象版本、PCIe 链路、最大时钟、功率上下限、MIG/persistence、
> CPU 型号与微码、NUMA 切分、driver/CUDA/torch 版本。
> 理由：**同型号 ≠ 同环境** —— 两张 A800 采的 CSV 对不上时，先比指纹再谈复现；
> `python -m casb.measurement.env --diff a/ENV.json b/ENV.json` 会逐字段指出差异。
> （`-q` 全文另走 `q_hash`，但**必须先剔除遥测行**——直接哈希会每次都变，等于没有哈希。）
> A800 实测真值举例：ECC `Disabled`、L2 **40.0 MiB**（只能从 CUDA 拿，nvidia-smi 给 `N/A`）、
> GPU 在 **NUMA node 0**（local CPUs `0-27,56-83`）、PCIe **gen4 x16**、SM 108 / CC 8.0。
