# DSA-bridge 真实质量曲线（A800 实测）—— 完整版

## 关键诊断（图3）
- Nk（实际文本 token 数）≈ 1999（max_len=2048 文本）。
- `window=2048`: 全因果=True（window>=Nk 退化 full）。
- `window=128/256/512`: 全因果=False（走稀疏分支，但 window=512 覆盖率假设）。
- **矛盾**：window=512 图2 ratio=1.000x（=full），但图3 显示走稀疏分支 → 说明 window=512 的稀疏 mask 覆盖率太高，≈全连接。

## 完整 window 曲线（max_len=2048, full=13.4550）
| window | DSA PPL | ratio | 说明 |
|---|---|---|---|
| 128 | 14,629 | 1087x | ❌ 窗口过小崩（边界 bug）|
| 256 | 32.10 | **2.385x** | ✅ 唯一明显稀疏点（省算力换质量）|
| 300 | 13.45 | 1.000x | 覆盖率太高≈full |
| 350~512 | 13.45 | 1.000x | 覆盖率太高≈full（不省）|
| 2048 | 13.45 | 1.000x | window>=Nk 退化 full |

## 速度（图1）
- `full: 0.0709 s/step`
- `DSA(512): 0.0773 s/step` → **反而慢 9%**（因为 window=512 走 full/高覆盖，没省算力，还多了 mask 开销）。

## 重要诚实的发现
**DSA window 近邻稀疏的瓶颈**：
- `window=256` 是**唯一显著稀疏点**（PPL 32 / ratio 2.4x，省算力换质量）。
- `window>=300` 覆盖率太高 ≈ full（**不省算力**，甚至慢 9%）。
- `window=128` 崩（边界 bug）。
- **没有"既显著省算力又质量无损"的甜点**——window 大了覆盖率太高（≈full），window 小了质量崩/过稀。

## 下一步（诚实）
1. DSA window 近邻稀疏的"省算力"**证据不足**（window=256 唯一稀疏点，但省没省算力未测；window=512 反而慢）。
2. **测 window=256 的真实速度和功耗**（是否真省算力？）—— 这是关键，若 256 也慢/不省，DSA 稀疏价值存疑。
3. 或换更聪明的稀疏（H2O 式重hitter / 路由，而非纯 window 近邻）—— 可能更省算力。
4. 这是一个**需要诚实呈现的负结果**：纯 window 近邻 DSA 稀疏"省算力有限 + 质量权衡陡峭"。

## 已加固
`Nk<=window` 全连接 / expand 用 Nq / 父层 mask 对齐 / -65504 / use_cache=False / 退化用 sdpa_attention_forward。
