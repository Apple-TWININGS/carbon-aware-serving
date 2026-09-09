# Reproducibility & Real-Data Status

> 本文档记录 CASB 从「论文幻觉数据」到「真实可复现」的当前进度与诚实边界。
> **每一处数字都标注了来源：真实 / 待测 / 需凭据 —— 绝不伪造。**

## 1. 真实碳强度（子项 1 — 已落地 2/3 区）

| 区域 | 数据来源 | 粒度 | 统计 | 状态 |
|---|---|---|---|---|
| **UK** | National Grid ESO Carbon Intensity API（`fetch_carbon.py --source uk`）| 30min | 17,537 点；**min 14 / max 303 / mean 125.1 / std 59.9** | ✅ 真实时序 |
| **CAISO** | EPA eGRID 2022（`--source egrid`，子区 CAMX）| 年度常量 | **225.6 gCO2/kWh** | ✅ 真实（年度/区域均值）|
| **RTE/France** | electricitymaps（需 key）/ RTE portal（需 token）| — | — | ⚠️ 需凭据，未纳入 |

> ⚠️ **诚实提醒**：论文 Table 1 声称 UK mean=223 / CAISO mean=251 是**幻觉**。真实 UK 2024 均值 **125.1**，CAISO 年度 **225.6** —— 都比论文低。这意味着真实碳减排空间小于论文假设，**必须按真实数据重写**。

## 2. 真实离线回放（子项 4 — 已用真实 A800 满载功耗落地）

`eval/replay_policy.py` 用真实 UK 碳强度 + **A800 真实满载功耗**驱动 CASB 多策略。

**真实 Table 1（A800 满载功耗，full=182.23W，bridge=120W 估算）**

| policy | uk:gCO2e(int) | uk:vsFull | bridge% | switches |
|---|---|---|---|---|
| Always-Full | 199,927,486 | 0.00% | 0.0 | 0 |
| Always-Bridge | 131,652,720 | **34.15%** | 100.0 | 0 |
| **CASB** | 193,765,055 | **3.08%** | 7.9 | 508 |
| Oracle | 146,561,318 | 26.69% | 59.5 | — |

- **真实**：full 功耗（A800 实测满载 mean=182.23W，校准后 178.1W）、UK 碳强度（mean=125.1）、决策/切换频率（508/年）/Full:Bridge 比例。
- **待测**：bridge 功耗（120W = 0.68×182.23W 估算，< full 方向正确，真实值待 H2O 实测）。
- 数据来源：`data/measurements/2026-09-08T223517Z/`（满载 407样本@100ms）+ `table1_real.csv`。
- 关键观察：**真实 UK 碳 mean=125 + 满载功耗 182W → CASB 省 3.08%，Always-Bridge 省 34.15%**。远低于论文幻觉的 27.4%，因真实电网更清洁、且满载功耗(182W)远低于论文假设的 279W。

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

**真实结果（Qwen2-7B，A800 实测）**

| 配置 | 满载功耗（校准） | 速度 | perf-per-watt |
|---|---|---|---|
| **full** | 178.1W | 49.9 tok/s | **0.280** |
| DSA-SDPA（稀疏 mask） | 157.5W | 34.8 tok/s | 0.221 |
| **DSA-Triton（融合 kernel）** | **158.7W** | **43.5 tok/s** | **0.274** |

- **DSA-Triton 省电 ~10.9%**（158.7W vs 178.1W 校准）
- **速度只慢 12.8%**（43.5 vs 49.9 tok/s），远好于 DSA-SDPA（慢 30%）
- **perf-per-watt 基本持平**（0.274 vs 0.280）——比 DSA-SDPA（0.221）显著改善
- 数据来源：`data/measurements/dsa/power_log_dsa.csv` + `casb-real/dsa_vs_full.json`
- **诚实 trade-off**：省电 + 接近全速，但**质量掉点**（Qwen2-7B 的 DSA-bridge MMLU 尚未用正确方法
  测——之前测的是 full，会误导。DSA 稀疏（TRITON_RESULTS 显示 cos 0.32~0.46）会掉质量，
  这是 bridge 的预期代价，论文必须如实写"省电 X% + 速度 -12.8% + 质量掉点 Y%"）。

## 4.1 参数消融（§7.5 真实版 — 真实碳强度驱动）

`eval/ablation.py` 用真实 UK 碳强度扫描三个维度，产出**真实**减排%/切换频率/bridge 比例；perplexity_gap 标「待测」（需 A800）。

| 维度 | 参数 | 减排% | 切换 | bridge% |
|---|---|---|---|---|
| 阈值 | th_low↑ (0.7→1.3 × q40) | 0.36→0.79 | 506→508 | 4.3→7.9 |
| EMA | α=0.1 / 0.3 / 0.5 / 1.0 | 0.82/0.79/0.73/0.82 | 430/508/512/522 | 8.2/7.9/7.2/8.2 |
| drift | recover 0.90 / 0.95 / 0.98 | 1.73/0.79/0.26 | 870/508/200 | 16.9/7.9/2.5 |

> 关键观察（诚实）：真实 UK 电网门槛太低（mean 125）→ 整体减排远低于论文幻觉的 27.4%。
> 但**趋势方向真实**（drift recover 越大减排越少、EMA α 权衡清晰），这是可信的消融图。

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
