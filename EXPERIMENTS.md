# EXPERIMENTS.md — 四个待跑实验（把外推换成实测）

**状态：全部为「已写好代码、尚未执行」。** 本文件是这四个实验的契约：接口、判据、
以及"如果结果是反面，论文该怎么写"。任何结果落地后，先更新本文件的进度表，再更新
`PAPER.md` 与 `README.md`。

## 为什么有这份文件

评审意见里有三处硬伤不能用文字修补，只能补测量：

| 硬伤 | 现在的问题 | 由哪个实验解决 |
|---|---|---|
| **R1 账本里没有主机** | 全部数字是 GPU-only；门控的 33.7% 若主机不睡，节点级只剩 10–25%（`PAPER.md` §3.5） | **E2** |
| **R2 精度声明没有误差棒** | 0.03% / 0.2% / 0.06 pp 都低于会话间漂移（~3%） | **E4** |
| **R3 层级表只测了静态批** | 唯一的正面杠杆可能在 continuous batching 下不成立；fp8/int8/KV 量化完全没测 | **E3** |
| （转机）| σ 只在 λ=4 测过，λ* 纯属算术 | **E1** |

---

## 通用协议

1. **测量链与 `PAPER.md` §4.1 一致**：`nvidia-smi --query-gpu=power.draw` 100 ms 采样；
   负载段均值取 `≥100 W` 的样本、两端各裁 0.5 s；空闲取静置 ≥8 s 的中位。
2. **口径只认 `eval/canonical.py`**：新产物一律通过 `canonical.py` 暴露常量，并由
   `tests/test_canonical.py` 从原始产物重算校验。脚本里不许再写死物理常量。
3. **产物命名**：远端脚本写 `/root/autodl-tmp/lever_audit/<name>.json`，本地分析读
   `data/results/<name>_a800.json`。取回走 `python scripts/fetch_audit.py`。
4. **每个产物必须自描述**：至少含 `model`、`started_utc`、`load_type`、`gpu_indices`、
   `sampling_hz`、`rows`。缺字段的产物由分析脚本拒绝加载（而不是给个默认值）。
5. **不许外推**：分析脚本遇到缺失产物必须报错退出（非零），不得回退到常量。
6. **报告要求**：每个实验结束后在 `PAPER.md` 对应小节写三段——测到了什么、与原假设
   差多少、以及"这条结论的适用边界因此变成了什么"。

远程执行模板：

```bash
python scripts/remote_run.py remote/<script>.py /root/autodl-tmp/lever_audit -- <args>
python scripts/fetch_audit.py
python eval/<analysis>.py
```

---

## E1 ★★★ σ(λ)：把 λ* 从算术变成相图

**代码**：`remote/sweep_load_regime.py` → `data/results/load_regime_a800.json`；
`eval/sigma_curve.py` → `figures/fig3_sigma_curve.png`

**做什么**：用 Poisson 到达（不是固定批间隔）产生负载，扫
`λ ∈ {4, 16, 64, 256, 1024, λ*, 4000, 6651}` tok/s；每个点测占用率、负载段功率、
吞吐、以及在该点下的"每 token 总能耗"。同一负载下跑两条策略对照：
碳盲（固定周期唤醒）vs 碳感知（按真实 UK 轨迹选窗口）。

**要回答的问题**：σ(λ) 真的是 0.198% → 50%（=λ*）→ 77%（吞吐上限）吗？
在 λ ≥ λ* 时，碳感知策略的总碳是否**第一次**显著优于碳盲？

> **dry-run 已经给出一个必须先说清楚的可行性边界**（`--dry-run` 的算术，不是实测）：
> 进程退出式门控每个窗口要付 ~11.6 s 冷启动 + ~4.9 s 满批，即一个 ON 窗口只能覆盖
> ~32.8k token ⇒ 门控能跟上的到达率上限 `λ_gate ≈ 1989 tok/s`。λ=2016（=λ*）以上
> 门控**跟不上到达**（ON 占比 >100%），脚本会如实记 `kind=policy_skipped` 而不是硬跑。
> 因此本实验分两半：**σ(λ) 曲线在所有 λ 上都能测**（它只用负载段的功率与吞吐，
> 不需要门控）；而**策略对照只在 λ < λ_gate 可行**。
> 这本身就是一条结论：**σ 上升到 50% 的区间，恰好是门控通道失效的区间**——
> 高利用率下"想选时段"没有余量，"想省待机"也没有余量，两条路同时关闭。

**判据**：

- **支持论文**：λ=4 时两条策略总量差 <1%；在可行区间内（λ 接近但不超 λ_gate）
  差异显著变大；σ(λ) 与 `Δe / (P_idle/λ + Δe)` 的算术预测在 ±20% 内。
  （⚠️ σ 的定义全仓库统一为 **Δe 占比**，见 `eval/shiftability.py`；它只占总能量 0.198%
  的那一侧。**不要**把它写成 `P_idle/λ / (…)`——那是它的补集（99.8%），
  写反会让"σ<0.4%"变成"σ>99%"。分析脚本两个都打印，但**以 Δe 占比为准**。）
- **不利于论文**：整个可行区间内差异都 <1%。那么论文主线改写为——"调度自由度不在 λ，
  而在实例边界"，λ* 只作为空闲项与增量项的交点，不再作为"转机"。

**跑法**（`--policy-lambdas auto` 会挑 λ=4 与最接近 λ* 的点，但后者默认会被跳过）：

```bash
# λ=4 那一对：约 18 min；负载扫描另需约 26 min
python scripts/remote_run.py remote/sweep_load_regime.py /root/autodl-tmp/lever_audit
# 想在 λ≈λ* 处也拿到策略对照，必须把策略批调大（否则 λ_gate≈1989 < λ*=2016，门控跟不上）：
#   --policy-batch 320 → λ=2016 可行（C=1，约 177 窗口，≈112 min/策略）
python scripts/remote_run.py remote/sweep_load_regime.py /root/autodl-tmp/lever_audit \
    -- --policy-batch 320 --out /root/autodl-tmp/lever_audit/load_regime_a800.json
python scripts/fetch_results.py load_regime_a800.json
python eval/sigma_curve.py
```

**成本**：单卡 1–3 小时（dry-run 估：负载扫描 ≈26 min；λ=4 策略对 ≈18 min；
若加 `--policy-batch 320` 的高 λ 对照，再加约 4 小时）。

**这张图是论文的招牌**：σ(λ) + λ* 标注 + 文献工作所处区间。无论如何都要出。

---

## E2 ★★★ 节点级功耗与实例释放

**代码**：`remote/measure_node_power.py` → `data/results/node_power_a800.json`；
`eval/node_power_report.py`

**做什么**：三条互为补充的路径，按可得性降级，**每条都要如实报告拿到了哪条**：

1. **墙插功率计**（智能插座 HTTP API，如 Shelly/Tasmota）：量**整机**（主机 + 卡）。
   A/B：常开 vs 进程退出式门控，各 ≥30 个窗口。
2. **带外管理**：`ipmitool dcmi power reading` 或 Redfish `/Chassis` 功耗——
   有 BMC 的机器才有。
3. **云商碳报告**：同一负载跑两周，A 常开 / B 门控，读 GCP Carbon Footprint 或
   AWS CCFT。粒度粗，但**这是唯一能验证"实例释放 ⇒ standby=0"的公开数据**。

**要回答的问题**：`PAPER.md` §3.5 那张敏感度表里的 `P_host` 到底是多少？
门控的节点级节省是 33.7%（主机同睡）、21%（40 W 主机）、还是 16%（80 W 主机）？

**判据**：

- **支持论文**：节点级节省 ≥ 25%，且主机在门控期确实降到 <10 W。
- **削弱论文（更可能）**：主机仍以 40–80 W 待机 ⇒ 论文必须把 33.7% 全局改标为
  **GPU-only 上界**，并在摘要与结论里给出节点级区间。**这不算失败**，它把
  "容器内测不到"变成了一个带数字的边界。

**成本**：路径 1 约 $20 硬件 + 半天；路径 3 两周挂机（几乎零人力）。

---

## E3 ★★★ 真实服务栈下的杠杆层级

**代码**：`remote/serve_vllm_levers.py` → `data/results/vllm_levers_a800.json`；
`eval/vllm_lever_summary.py`

**做什么**：vLLM（continuous batching）上重跑 `PAPER.md` §5.1 的层级表，并补上现在
完全没测的杠杆：

- 并发/batch 1 → 256（vLLM 的 `max_num_seqs`）
- **fp8 / int8 权重**（A800 上有 fp8 路径则用，否则 int8 权重 + 反量化开销如实记）
- **KV-cache 量化**（fp8 KV）
- speculative decoding（若有 draft model）
- prompt/输出长度（复现）

**要回答的问题**：静态批下的"只有 batch 是一阶杠杆"在 continuous batching 下还成立吗？

**判据**：

- **支持论文**：batch 的动态范围仍是其余杠杆的 ≥10 倍，且非 batch 杠杆都 <20%。
- **不利于论文**：任一非 batch 杠杆 ≥1.20× ⇒ `PAPER.md` §5.1 的措辞必须从
  "batch 之外没有一阶杠杆"退回 "在静态批服务模型下…"，并把量化重新列为第二阶杠杆。
  （§5.1 现已加了这条 caveat，E3 的作用是把它变成实测。）
- **第三种结果（本卡很可能落到这里）**：fp8 权重与 fp8 KV 缓存需要 SM89+，
  而 A800 是 **SM80**，vLLM 的 fp8 路径大概率返回 `unsupported`。那么该杠杆应记为
  **undecidable，而不是"无影响"**——两者是完全不同的结论，分析脚本会分开报。
  想让它可判：装 `bitsandbytes` 走 int8，或把 `--precisions` 指向已量化的
  GPTQ/AWQ 模型（网格是 CLI 驱动的）。

**成本**：单卡 4–6 小时（dry-run 默认网格 19 行 / 9 个引擎，估 ≈46 min，
跑起来后按实测自校准）。

---

## E4 ★★ 误差棒：把"精度声明"变成统计声明

**代码**：`remote/repeat_and_ci.py` → `data/results/repeat_a800.json`；
`eval/uncertainty.py` → `data/results/uncertainty.json`

**做什么**：对关键配置各跑 **n ≥ 5** 次独立运行（含进程重启、跨日期、随机顺序），
并在**同一会话内**重新标定全部空闲态（服务态空闲、进程退出地板、仅建上下文）。
输出：每个量的均值 ± 95% CI（bootstrap 或 Student-t），以及会话内 vs 会话间的方差分解。

需要重复的对象至少包括：`Δe(B)` 的 batch 曲线、门控 J/token、常开 J/token、
闭环总碳、以及 §4.5 里那三个"不可分辨"的量。

**判据**：

- 输出一张"量 / 均值 / 95% CI / 会话间成分 / 能否分辨"的表，直接替换
  `PAPER.md` §4.5 的第二张表。
- 任何 CI 跨 0 的结论一律写成**零结果**（例如时间选择通道：预期落在这里）。
- CI 方法按 n 自动选：**n ≥ 8 用 bootstrap（20000 次重采样），n < 8 用 Student-t**
  （n=5 时 bootstrap 只有 C(9,5)=126 个不同重采样，尾部被截断）。默认 n=5 ⇒ 用 t。

**成本**：默认计划 ≈38 min（4 态单会话标定 + 10 个重复单元）。⚠️ 默认计划**不含**
deadline 扫描与"24 h 占空比铺开"、"时间选择"那几个 §4.5 里的量——它们在 claims 表里
会打印 **not measured**。要把预算花出去：`--unit-gap-s`、`--horizon-h`，或跨天用
`--resume`（同一 `--out`/n/seed/batches/lam）——**跨日期重复才是"会话间方差"的来源**。

---

## 进度表

| 实验 | 代码 | 产物 | 状态 |
|---|---|---|---|
| E1 σ(λ) 相图 | `remote/sweep_load_regime.py` / `eval/sigma_curve.py` | `load_regime_a800.json` | 🔄 进行中 |
| E2 节点级功耗 | `remote/measure_node_power.py` / `eval/node_power_report.py` | `node_power_a800.json` | ⏳ 未跑 |
| E3 vLLM 层级 | `remote/serve_vllm_levers.py` / `eval/vllm_lever_summary.py` | `vllm_levers_a800.json` | ⏳ 未跑 |
| E4 可重复性 | `remote/repeat_and_ci.py` / `eval/uncertainty.py` | `repeat_a800.json` | ✅ **已跑**（2026-09-15，n=5，2 会话，35 行）：批跨度 **74.9× [72.8, 76.9]** 复现（原 70.6×）；门控节省**改为 28.6% [27.2, 30.0]**（原 33.7%）；「三路径 0.03% 一致」被否（实为共用同一地板常量，重算后差 −6.85%）；会话间 idle 散布 3.9–7.4% |

## 还要顺手修的（不需要新实验）

- **口径统一**：`eval/flexibility_curve.py` 已改为读 canonical 的 45.67 W 地板，
  不再用 48.53 —— 论文里"两张表两个地板"的道歉可以删掉。
- **闭环重跑**：`canonical.CLOSED_LOOP` 与 `DEADLINE_SWEEP` 是修复前阈值跑的，
  重跑后才能把 `PAPER.md` §5.5 的 caveat 从"引用时注明"升级为"已重跑"。
