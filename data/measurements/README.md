# Raw Power Measurements — 原始功耗日志

> **同事问的"16 秒原始日志"就在这个目录里。**
> 每份日志都是自描述的（含 `MANIFEST.json`），任何人拿到都能复现出同样的 gCO2e/token。

## 目录结构

```
data/measurements/
├── README.md              <- 本文件
└── <UTC 时间戳>/          <- 每次采集一个目录（不可变，可归档）
    ├── power_log.csv      <- 原始采样：160 行 @ 100ms（同事要的"16 秒日志"）
    ├── carbon_trace.csv   <- 对齐的碳强度序列（同网格，行索引对齐）
    ├── MANIFEST.json      <- 采样契约 / 校准 / 碳源 / 环境指纹 / 命令行
    ├── ENV.json           <- **完整环境指纹**（含 nvidia-smi 原始 dump，供审计）
    └── metrics.json       <- eval.metrics 复现结果（gCO2e/token 等）
```

示例（本次合成的 `e2e_smoke/`）：
```
power_log.csv    — 159 行，elapsed_ms(ms), gpu_index, power_w(W), carbon_intensity
carbon_trace.csv — 同网格碳强度，elapsed_ms 从 0 起步
MANIFEST.json    — schema_version=1.1, calibration factor=1.023, duration=16s,
                   environment.env_hash / q_hash / state_hash（见下）
ENV.json         — 环境指纹全文：不变量 / 遥测 / 原始 nvidia-smi -q
```

## 环境指纹：为什么两份 CSV 会在"同型号卡"上对不上

只要 `power_log.csv` 在不同机器上采，就可能对不上——而**同型号不等于同环境**。
`env_hash` 就是为了让这件事**一眼可查**（`casb/measurement/env.py`）：

| 哈希 | 覆盖什么 | 用途 |
|---|---|---|
| `env_hash` | 不变量：ECC 开关、**L2 cache 大小**、GPU 挂在哪颗 **NUMA node**、VBIOS、板号/料号、PDI、Inforom/ECC 对象版本、PCIe 链路、最大时钟、功率上下限、MIG/persistence、CPU 型号与微码、NUMA 切分、driver/CUDA/torch | **"是不是同一台机器"的判据；可复现性看它** |
| `q_hash` | `nvidia-smi -q` **全文**归一化后（带层级路径 + 剔遥测 + **排序**） | "全字段"的兜底：NVIDIA 新加字段会自动进来 |
| `state_hash` | 遥测：power.draw、温度、当前时钟、占用率… | 反向用：判断两次采集**状态**是否一致（冷卡/空闲/满载） |

⚠️ **`state_hash` 不是可复现性证明**，产物里也这么写着：它抓的是**不稳定信号**的快照
（`power.draw` 下一秒就是另一个值、温度随负载单调爬）。两个相同的 `state_hash` 是好运，
不同的也不说明谁错。它唯一的正当用途是**解释**差异——
"这份是冷卡空闲时采的，那份是满载之后采的"。**判可复现性看 `env_hash`。**

⚠️ 为什么不能"把 `nvidia-smi -q` 直接哈希"：`-q` 里**混着活遥测**，
直接哈希每次都不一样，哈希立刻失去意义。所以遥测必须在哈希**之前**被分离出去。

⚠️ `q_hash` 的三步归一化，每一步都对应一个实测到的坑：

1. **带层级路径**：A800 的 `-q` 有 153 个叶子标签，其中 **28 个重名**——`current` 一个就出现
   **7 次**（MIG Mode / ECC Mode / Power Smoothing …）。不带路径，改了一个分不清是哪个。
2. **排序**：`-q` 每次输出都不逐字节相同（第一处差异就是 `Timestamp`），而节顺序也没有契约。
   排序之后，**输出顺序怎么抖都不影响哈希**。
3. **进程行整块丢弃**：它们按 **PID** 排序、PID 每次都变，留着会让 `q_hash` 在**有进程运行
   的机器上**每次都变——而空闲卡上进程块是空的，所以这个问题在测试时特别容易漏掉。

`q_hash_meta` 记着 `kept / dropped / sections / driver_version`：万一哪天驱动把所有标签都改了名，
`kept` 会塌下来，一眼就能分辨"环境真变了"和"厂商改了字段名"。

⚠️ 另外两个真机实测的坑（都写进了模块注释，免得再踩）：
- **L2 cache 拿不到就是拿不到**：`l2_cache_size` **不是**合法 query 字段，
  `nvidia-smi -q -d ECC` 只给 `SRAM L2 : N/A`。⇒ 只能从 CUDA 设备属性取
  （torch 的 `get_device_properties().L2_cache_size`，A800 实测 **40.0 MiB**）；
  取不到就记 `null` 并写明来源缺失，**绝不填 0**（填 0 会让两张卡"看起来一样"）。
- **BDF 必须归一化**：nvidia-smi 报 `00000000:52:00.0`，sysfs 要 `0000:52:00.0`。
  不归一化的话 `/sys/bus/pci/devices/<bdf>/numa_node` **永远不存在**，
  NUMA 就会静默读成 `None` —— 而那正是"两张卡对不上"最常见的真因。

比对两次采集的指纹：

```bash
python -m casb.measurement.env                                   # 打印本机指纹摘要
python -m casb.measurement.env --json /tmp/env_a.json            # 落盘
python -m casb.measurement.env --diff a/ENV.json b/ENV.json      # 差在哪个字段（逐字段列出）
python -m casb.measurement.env --q-stability                     # ⭐ 自测：q_hash 稳不稳
```

**`--q-stability` 是这条性质的自测工具**，不是可选项。它的由来：第一版归一化"自认为剔干净了"，
结果连续两次跑出**不同的 `q_hash`**；逐行查出差的就是 `pci/tx throughput = 400 KB/s` vs `600 KB/s`
（PCIe 吞吐计数器是活遥测）。修好后实测：连续 3 次 `-q`，规范行逐行一致（keep 90 / drop 113），
`q_hash` 两次独立调用完全相同，而 `state_hash` 照常变——三个哈希各司其职。

> 教训写在这里：**「我以为剔干净了」不算数，得有一个可自测的性质。**
> 所以这条诊断留在了工具里（`stable=False` 时非零退出），而不是只在这份文档里说一句"应该稳"。

## 快速复现

```bash
# 1. 复现 gCO2e/token（从已有日志，确定性）
python -m eval.metrics --input data/measurements/e2e_smoke/ --tokens 1000000

# 2. 重新采集一份（AutoDL / 有 GPU 的机器）
python scripts/collect_16s.py --load --carbon-profile adversarial_spike

# 3. 端到端冒烟（无 GPU 也能跑，用合成采样器验证整条链路）
python scripts/_e2e_smoke.py
```

## 采样契约（审稿人/同事逐项核对，勿改；改则升 schema_version）

| 项 | 值 | 依据 |
|---|---|---|
| `interval_ms` | **100** | 匹配 PDU/Yokogawa 参考采样率；低于 1s 才能捕捉调度瞬态 |
| `duration_s` | 16 | 对应"16 秒原始日志" |
| `power_w` | `nvidia-smi --query-gpu=power.draw` | 瞬时功耗，真实物理测量 |
| 校准 | `measured = raw / 1.023` | Yokogawa 比对：软件读数 +2.3% 偏高（论文 Sec 8.1）|
| gCO2e | `Σ power_measured(t) · C(t) · dt_hr` | `dt_hr = 100ms/3600` |
| PUE | 1.25（实测 1.08 已折算）| GPU-attributed，**不可外推整机** |

## 对齐约定（确定性核心）

`power_log.csv` 第 **i** 行功耗样本 ↔ `carbon_trace.csv` 第 **i** 个碳强度点（
`elapsed_ms` 均从 0 起步、步长 `interval_ms`）。`eval.metrics` 按**行索引**累加，
无任何时间戳查表误差。这条约定有专门的回归测试
（`tests/test_collection.py::test_carbon_alignment_index_based`）守护。

## ⚠️ 重要：当前是合成数据

`e2e_smoke/` 和默认采集用的是**合成碳强度 + 合成/空载功耗**，仅用于：
- 验证采集→复现整条链路的**正确性与确定性**
- 本地开发、CI、无 GPU 环境

**这不是发表数据。** 发表所需数据必须用：
1. **真实 GPU 功耗**：在 AutoDL / A800 上跑 `collect_16s.py`（自动走 nvidia-smi）
2. **真实电网碳强度**：把合成 trace 换成 Elexon(CAISO/RTE) 5 分钟数据，
   写入 `carbon_trace.csv` 同网格即可，**无需改代码**

## FAQ

**Q：原始 16 秒日志在哪？**
A：就在某个 `<UTC>/power_log.csv`。`MANIFEST.json` 记录了完整环境（含 `env_hash`），
`ENV.json` 是环境指纹全文，可归档可追溯。

**Q：两份 CSV 算出来不一样，怎么知道是不是机器的锅？**
A：比 `env_hash`。`python -m casb.measurement.env --diff a/ENV.json b/ENV.json`
会**逐字段**列出差在哪（ECC 开关？L2 大小？NUMA 挂点？VBIOS？功率上限？）。
列表为空才说明是同一环境，问题在数据而不在机器。

**Q：为什么 100ms 不是 1s？**
A：碳感知调度在每次 decode step 决策，1s 采样会漏掉 bridge/full 切换的瞬态。

**Q：怎么验证数字对不对？**
A：`eval.metrics` 读这两个 CSV + 校准系数，确定性积分 → `metrics.json`。
同一份输入永远得到同一份输出。
