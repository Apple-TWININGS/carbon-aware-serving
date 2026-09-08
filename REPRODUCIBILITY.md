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

## 2. 真实离线回放（子项 4 — 落地）

`eval/replay_policy.py` 用真实碳强度 + 真实功耗驱动 CASB 多策略（Always-Full / Always-Bridge / CASB / Oracle）。

**真实 Table 1（窗口积分 gCO2e，相对 Always-Full 减排%）**

| policy | uk:gCO2e | uk:vsFull | caiso:gCO2e | caiso:vsFull |
|---|---|---|---|---|
| Always-Full | 228,527,180 | 0.00% | 1,127,999 | 0.00% |
| Always-Bridge | 208,450,140 | 8.79% | 1,028,900 | 8.79% |
| **CASB** | 226,715,041 | **0.79%** | 1,076,385 | **4.58%** |
| Oracle | 212,834,198 | 6.87% | 1,028,900 | 8.79% |

- **策略决策 / 切换频率 / Full:Bridge 比例 = 真实**
- **gCO2e 绝对量**依赖每模式功耗。回放默认 full=208.3W（真实 A800 基准均值）、bridge=190W（0.68×full 推算，**待 A800 实测覆盖**）。
- 关键观察：**UK 真实碳更低（mean 125）→ CASB 减排仅 0.79%**；CAISO 碳更高（225.6）→ CASB 省 4.58%、桥接比例 52%。**远低于论文幻觉的 27.4%。**

## 3. 真实质量评测（子项 3 — 脚本就绪，待 A800）

- `eval/run_quality_bench.py --mode full`：**真实 PPL**（可立即跑）
- `--mode bridge`：走 `casb/bridging/h2o_attn.py` 的 H2O/滑窗 hook，产生**真实 bridge PPL**（需 A800 + torch-GPU）
- MMLU/GSM8K：指向 `lm-evaluation-harness`（真实 few-shot），**不伪造分数**
- **quality_loss 目前标「待测」** —— 无真实 bridge 评测

## 4. Pareto（子项 5 — 骨架已出，待真实 quality_loss）

- gCO2e 轴：**真实**（来自回放）
- quality_loss 轴：已测点真实；未测标 `TBD`（`plot_pareto.py` 不编造数值）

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
