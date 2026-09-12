# carbon-aware-serving (CASB)

碳感知 LLM 推理调度：利用电网碳强度波动，动态在 **Full Attention** 与 **近似 bridge** 之间切换，
在用户感知不崩的前提下最大化绿色算力。全部结果基于 **A800 真机实测**，真实可复现。

## 为什么值得看（真实结果）

### 头条：碳杠杆的层级与文献假设相反（A800 实测，见 [`LEVER_AUDIT.md`](LEVER_AUDIT.md)）

把所有旋钮放在同一口径（增量能量 `Δe = (P_act−P_idle)/throughput`，基线取**服务态**
空闲 68.98 W）上比较：

| 旋钮 | 动态范围 |
|---|---|
| **batch 1→256** | **70.6×** |
| prompt 长度 28→1259 字符 | 1.13× |
| dtype（fp16 vs bf16） | 1.10×（fp16 更差） |
| 生成长度 32→512 token | 1.03× |

**batch 之外没有一阶杠杆。** 且 batch 是**吞吐**杠杆而非功率杠杆：功率 +56.3% 而 Δe 降 70.6×。

把「灵活性」化成一个标量 D（单请求最大延迟），三条通道共用同一个 D：

| D | 主导通道 | 节省（λ=4 tok/s） |
|---|---|---|
| ≤40 s | 凑批 batch | 12.1% |
| ≥60 s | **占空比 duty** | **28–30%** |
| 24 h | 时间选择 temp | 仅 +0.1 pp |

另有一条不依赖「等待」的通道：**consolidation**（把 K 个租户合并到一张卡）。
实测 K 个模型常驻时空闲功率只涨 5.3%（66.79 → 70.36 W），而显存严格线性增长——
**空闲基线是每卡的，不是每模型的**：

| K | P_idle | 每租户空闲 | 每租户节省（λ=4 tok/s） |
|---|---|---|---|
| 1 | 66.79 W | 66.79 W | — |
| 2 | 67.42 W | 33.71 W | 49.4% |
| 4 | 70.36 W | 17.59 W | **73.5%** |

但共驻**不提高吞吐**（单卡在 K=1 时已被 batch 打满，聚合 tok/s 在噪声内不变）。
所以 consolidation 的收益**不在吞吐，在空闲摊销**——把这点读错会把预期的饱和行为
误判成「共驻损失」。

关键数据：`P_idle=68.98 W`（服务态）、`P_floor=48.53 W`（无 CUDA 上下文）、`T_wake=8.72 s`。
**占空比通道的收益几乎与流量无关**（各 λ 下 27–30%），而时间平移在 24 h 有 35% 的
`c*` 空间却几乎不兑现——因为它只乘在 Δe 上，而 λ=4 时 Δe 仅占总能耗 **0.33%**。

> 本领域主打的时间平移通道，在真实单实例流量下是最弱的。文献里的可观数字往往来自
> 把「可优化部分」当成了全部碳。

> **口径单一事实来源。** 全部头条数字集中在 `eval/canonical.py`，并由
> `tests/test_canonical.py` 从**原始功耗日志重算校验**；文档里的数字由
> `tests/test_lever_audit_doc.py` 守卫。此前同一批数字被手抄在四处，口径修正只改了
> 其中一两处，导致 README 说 178.1 W 而回放脚本说 189.36 W——两者都自称实测。

### 次级：bridge / 稀疏 attention 的负结果（均已更正）

- **DSA-bridge 工程实测**：省电 **10.9%** + 速度 **-12.8%**，但换算成**每 token 能量**
  是 **+2.2%**——「省电」来自吞吐下降，不是每单位工作更省。
  用实测满载功耗 189.36 W（full）/ 181.18 W（bridge）回放：**CASB −0.63%**，
  所有 bridge 策略均为负。这是上面方法学陷阱的第一个实例。
  > **更正**：此前写的「Always-Bridge 省 34.15%、CASB 省 3.08%」使用 bridge 功耗
  > = 120W 的**估算值**（0.68×full），且未做负载相位校正。已撤回。
- **诚实负结果**：`window` 近邻稀疏**没有可用的工作点** —— window=256 是唯一真正
  稀疏点，但 PPL 从 **13.45 升到 32.10（2.385×）**；window≥300 覆盖率≈全连接、
  **不省算力**，window=512 还因 mask 开销**慢 9%**。
  > **更正**：此前写的「PPL 崩到 141,978」是数值 bug（logits 含 NaN/Inf），已撤回。
  > 见 [`DSA_BASELINE.md`](DSA_BASELINE.md) 顶部。
- **真实 full 质量基线**：PPL（wikitext-103）= **11.28**；全量 MMLU = humanities
  **0.699** / other **0.634** / social **0.778** / stem **0.638**。

> 完整论文与全部真实数字见 [`RESULTS_PAPER.md`](RESULTS_PAPER.md) 与 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)。

## 目录
- `casb/`          **核心**：policy / bridging / 电网信号 / 能耗计量 / guardrail
- `physics/hmmp/`  HMMP 宇宙学 N 体模拟（质量守恒校验工具）
- `eval/`          真实回放 / 质量评测 / 杠杆审计 / 弹性曲线 / Pareto（一键打印真实数字）
- `remote/`        A800 真机测量脚本（杠杆扫描 / 功率态 / 唤醒代价）
- `scripts/`       数据采集 / 碳强度下载 / 远端执行与取回（`remote_run.py`、`fetch_audit.py`）
- `figures/`       论文图（fig1 杠杆裁决、fig2 灵活性–碳曲线）
- `tests/`         回归测试

## 快速验证
    pytest tests/ -q                   # 50 项，含口径守卫与文档数字守卫
    python eval/summary.py             # 一键打印全部权威数字（不持有任何数字）
    python eval/canonical.py           # 单一事实来源：每个数各带产出脚本与口径
    python eval/lever_summary.py       # 杠杆裁决表（A）
    python eval/flexibility_curve.py   # 灵活性–碳曲线（B，核心结果）
    python eval/plot_levers.py         # 出图 figures/fig{1,2}_*.png

## 诚实边界
- **真实**：碳强度（UK 2024 全量 17537 点 / 30 min）、功耗（A800 nvidia-smi 100 ms 采样）、
  PPL/MMLU、杠杆审计全部数字、功率态与唤醒代价。
- **模型简化（已标注）**：服务模型是**静态批**（同 prompt 同长度），非 continuous
  batching，因此延迟被**高估**；λ 为外生常量（单租户单实例）；占空比假设请求可缓冲。
- **已统一（此前不一致）**：`eval/summary.py` 曾内嵌一份负载相位稀释的旧口径
  （158.7 W / +2.2%），与 `LEVER_AUDIT.md` 的负载段校正值矛盾。该字典已删除，
  现在所有脚本读 `eval/canonical.py` 一处。
- **绝不伪造**：负结果（稀疏 PPL 崩、bridge 每 token 更耗能、时间平移不兑现）如实呈现。

## 复现
见 [`RUN_ON_A800.md`](RUN_ON_A800.md)（A800 真机步骤）与 [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)（数据来源清单）。
