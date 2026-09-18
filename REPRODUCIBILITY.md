# Reproducibility & Real-Data Status

> **30 秒版。** UK 2024 碳强度**真实**（17,537 点，均值 125.1 gCO₂/kWh）；full 质量**真实**
> （PPL 11.28、MMLU 全量已测）；**`+3.08%` 已撤回**，bridge 的每 token 能量比 full **高 9.8%**；
> bridge 质量**标「待测」不伪造**（H2O 在 Qwen2 上 NaN，已禁跑）；环境指纹覆盖
> ECC / L2 / NUMA / PCIe / driver；**未测项在 §9 一次性列清**。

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

`eval/replay_energy_correct.py`，真实 UK 碳曲线驱动 CASB 系列策略。

**为什么符号会翻转（先看这一句，再看数字）**：**三重口径误差叠加** ——
① bridge 功耗用了**从未实测**的估算值 120 W；② 「省电」实为**占空比差异**（full 91% vs bridge 83% 负载）；
③ 按**功率**计而非按**每 token 能量**计，漏掉 12.8% 的吞吐惩罚。
逐个修好后，所有用 bridge 的策略都从"省碳"变成**更耗碳**。详见 `PAPER.md` §6.1–6.4。

| policy | 旧称（已撤回） | **修正后** | 翻转原因 |
|---|---|---|---|
| Always-Full | 0.00% | 0.00% | —（基线）|
| Always-Bridge | +34.15% | **−9.76%** | ①+②+③ 全中 |
| CASB | +3.08% | **−0.63%** | ①（估算功耗进了头条）+③ |
| Oracle | +7.46% | −4.48% | ③ |
| FixedPeriod-4 | +17.07% | **−4.54%** | ②（占空比差异）|

> 更根本的是：该实验在低负载单实例上跑，**99% 的碳是空闲基线**，而精度切换
> 碰不到空闲基线（`LEVER_AUDIT.md` §E 的 σ 框架）——所以**即使口径全对，这条路也不通向省碳**。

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
| full | **189.36** | 49.9（原值） | **3.7947** |
| DSA-Triton | **181.18** | 43.5 ← **无产物** | 4.1651 ← **无产物** |

> ⚠️ **bridge 那一列的吞吐 43.5 没有任何测量产物。** 全仓库唯一的吞吐文件
> `casb-real/speed_compare.json` 里只有 `FULL 49.9 (10 generations)` 与
> `DSA 34.8 (3 generations)`——既没有 43.5，两个条目还不是同一个负载。
> **它已被一次专门为它做的测量替换**（`remote/measure_bridge_vs_full.py`：同模型、同 prompt、
> 同生成长度、同会话、三臂轮流跑、**吞吐与功率在同一时间窗内采样**，n=5、两个上下文）：

| ctx | 臂 | tok/s（95% CI） | 负载 W | **E/N (J/token)** | vs full |
|---|---|---|---|---|---|
| 256 | full | 47.41 [47.28, 48.02] | 178.07 | **3.7656** | — |
| 256 | bridge(triton) | 31.78 [31.45, 31.87] | 144.45 | 4.5709 | **+21.4%** [20.7, 21.6] |
| 2048 | full | 45.20 [44.59, 46.04] | 181.93 | **4.0161** | — |
| 2048 | bridge(triton) | 30.46 [29.42, 30.91] | 159.51 | 5.2752 | **+31.4%** [30.0, 33.1] |

- **功率是真的更低**：−12.3%（ctx=2048）到 **−18.9%**（ctx=256）。「省电 10.9%」错在
  **占空比**（全窗均值），但**方向成立**。
- **吞吐惩罚按实测 −32.6%**，比原先引用的 12.8% 大 **2.6 倍**。
- **因此每 token 能量 +21.4% ~ +31.4%，不是 +9.8%。** 符号方向被真机确认，且**幅度更大**
  ⇒ §6 撤回表里的负值（CASB −0.63%、Always-Bridge −9.76%）是**保守**的。
- perf-per-watt 之名具有误导性：它按功率算，不按能量算。
- 数据来源：`casb-real/power_log_load.csv` +
  `casb-real/measurements_dsa_triton/2026-09-09T065715Z/power_log.csv`
  （两份**功耗**原始日志都在库内，`tests/test_canonical.py` 逐点重算）；
  **吞吐以 `remote/measure_bridge_vs_full.py` 的产物为准**。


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
> 理由：**同型号 ≠ 同环境** —— 两张 A800 采的 CSV 对不上时，先比指纹再谈复现；
> `python -m casb.measurement.env --diff a/ENV.json b/ENV.json` 会逐字段指出差异。

**A800 实测真值（记录值，出处 `RUN_ON_A800.md` §3.2 与 `casb/measurement/env.py` 的实测注释）：**

| 字段 | A800 真值 | 从哪来 |
|---|---|---|
| ECC mode | `Disabled` | `nvidia-smi -q`（`ecc.mode.current`）|
| **L2 cache** | **40.0 MiB** | **CUDA**（`torch.cuda.get_device_properties`）——`nvidia-smi` 只给 `SRAM L2 : N/A`，`l2_cache_size` 不是合法 query 字段 |
| GPU 的 NUMA 挂点 | node **0**（local CPUs `0-27,56-83`）| **sysfs** `/sys/bus/pci/devices/<bdf>/numa_node`（nvidia-smi 的 BDF 必须先归一化，否则静默读成 `None`）|
| PCIe 链路 | **gen4 x16** | `nvidia-smi --query-gpu=pcie.link.gen.max,pcie.link.width.max` |
| SM 数 | **108** | `nvidia-smi`（`multi_processor_count`）|
| Compute capability | **8.0** | CUDA |
| 卡型 | A800 80GB PCIe | `nvidia-smi` |

> ⚠️ **库内没有 A800 的 `ENV.json`——这是已知缺口，如实标注。** 指纹功能是 2026-10 之后加的，
> 而那次采集留下的 `casb-real/MANIFEST_real.json` 的 `environment` 段里**只有**
> `hostname` / `cmdline` / `gpu_indices` / `load_type`，**没有三个哈希**。库内唯一的 `ENV.json`
> 是 `data/measurements/e2e_smoke/ENV.json`：一份**脱敏的无 GPU 冒烟夹具**
> （`gpu_available: false`，GPU 字段全为 `null`），用途是验证采集链与哈希在**没有卡**的机器上
> 也能跑通。⇒ 上表是**记录值**；**可复现的是采集机制，不是那份 JSON**。

## 9. 未测清单（一次列清，不必在别处找）

**本仓库没测的：**

| 未测项 | 为什么 | 影响哪条结论 |
|---|---|---|
| **主机 / 节点级功耗** | 容器内无插座/BMC（E2 未跑）| 门控 33.7% 只是 **GPU 口径**，是节点级**上界** |
| **实例级 standby 与冷启动** | 云控制面动作，容器内测不到 | σ→1 的场景只能写成**条件项**，不能写成结果 |
| **continuous batching** | 实例无 vllm 且磁盘不足（E3 未跑）| 层级表**只对静态批成立**，延迟被高估 |
| **fp8 / int8 与 KV 量化** | 同上，完全没测 | 「batch 之外没有一阶杠杆」的范围限定 |
| **限功耗 / DVFS** | `nvidia-smi -pl` 返回 `Insufficient Permissions`（E5 未跑）| 限功耗是**抬高 σ** 还是只是节流，未知 |
| **K>4 的共驻**；**共驻下的尾延迟** | 未做 | 73.5% 只在 K≤4、且未计尾延迟 |
| **UK 以外的电网** | CAISO 只有年度常量；France 缺凭据 | 全部碳数字限于 UK 2024 时序 |

**测了但**不**给结论的：**

- **bridge 质量**：H2O 稀疏 attention 在 Qwen2 / transformers 5.16 上多轮实测 NaN ⇒
  **已禁跑**（`_ppl_bridge` 拒绝），标「待测」；DSA 稀疏的 cos 相似度仅 0.32–0.46，会掉质量，
  属 bridge 的预期代价，如实标注而非隐瞒。
- **参数消融的绝对减排%**（§6）：旧口径，只可引用趋势方向与决策层产物。

**测了、结论是可引用的：** 见 `README.md` §0 的实测/探针总览（E1/E4/截止期扫描/共驻/冷启动/闭环/P1–P5）。
