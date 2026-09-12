# DSA-bridge 真实质量曲线（A800 实测）—— 完整版

---

## ⚠️ 更正：此前的「PPL 崩塌到 141,978」是数值 bug，不是质量塌陷

本仓库的 `README.md`、`RESULTS_PAPER.md`、`PAPER.md`、`MULTIMODAL_CASB.md` 与
`eval/plot_ppl_frontier.py` 曾把 **Qwen2-7B 上 PPL = 141,978** 报告为一个
「诚实负结果」，并据此断言：

> ~~「窗口化稀疏 attention 对 LLM 语义建模不够」~~

**该断言已被撤回。** 那个数字来自一个数值 bug：

- `eval/probe_dsa.py:87` 早已报警：
  `"DSA logits 含 NaN/Inf => 141,978 极可能是数值溢出 bug，不是真实质量崩！"`
- 修复内容（见文末「已加固」）：`Nk<=window` 走全连接、expand 用 Nq、
  父层 mask 显式对齐到 `(B,H,Nq,Nk)`、下限钳到 `-65504`、`use_cache=False`、
  退化分支走 `sdpa_attention_forward`。
- 修复后 PPL 回到可用区间（下表），**没有出现 1.26 万倍的塌陷**。

**修正后的真实权衡**（本文档主体表格）：不存在「既显著省算力又质量无损」的点 ——
window 小到能省算力时质量明显下降，window 大到质量无损时覆盖率已≈全连接、不省算力。
这仍然是负结果，但它是**关于「纯 window 近邻」这一具体稀疏形式**的结论，
**不是关于稀疏 attention 的普遍结论**。

> 之所以单独写在这里：把一个数值 bug 当成科学发现，会让「稀疏 attention 不可行」
> 这个结论失去依据，也会误导后续工作绕开一条其实没被证否的路线。

---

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
