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
    ├── MANIFEST.json      <- 采样契约 / 校准 / 碳源 / 环境 / 命令行
    └── metrics.json       <- eval.metrics 复现结果（gCO2e/token 等）
```

示例（本次合成的 `e2e_smoke/`）：
```
power_log.csv    — 159 行，elapsed_ms(ms), gpu_index, power_w(W), carbon_intensity
carbon_trace.csv — 同网格碳强度，elapsed_ms 从 0 起步
MANIFEST.json    — schema_version=1.0, calibration factor=1.023, duration=16s
```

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

**这不是发表数据。** 论文 Table 1 的 5.018 gCO2e/1M tok 必须用：
1. **真实 GPU 功耗**：在 AutoDL / 8×H100 上跑 `collect_16s.py`（自动走 nvidia-smi）
2. **真实电网碳强度**：把合成 trace 换成 Elexon(CAISO/RTE) 5 分钟数据，
   写入 `carbon_trace.csv` 同网格即可，**无需改代码**

## FAQ

**Q：原始 16 秒日志在哪？**
A：就在某个 `<UTC>/power_log.csv`。`MANIFEST.json` 记录了完整环境，可归档可追溯。

**Q：为什么 100ms 不是 1s？**
A：碳感知调度在每次 decode step 决策，1s 采样会漏掉 bridge/full 切换的瞬态。

**Q：怎么验证数字对不对？**
A：`eval.metrics` 读这两个 CSV + 校准系数，确定性积分 → `metrics.json`。
同一份输入永远得到同一份输出。
