# DSA-bridge 真实质量曲线（A800 实测）

> 这是 DSA 稀疏 attention 作为 CASB bridge 的**真实可用**质量曲线（非 bug 崩溃）。
> 关键：此前 141,978/12万是 bug；现在修复后 DSA 稀疏真生效，质量可控。

## 完整 window 曲线（Qwen2-7B, wikitext-103, use_cache=False）

### 短文本（max_len=512）
| window | DSA PPL | ratio | 说明 |
|---|---|---|---|
| 384+ | 13.45 | 1.000x | 全连接（window≥文本长度），无损 |
| 0 | 11.39 | ≈1.0x | 强制 full（native 11.38）|

### 长文本（max_len=2048）—— 能看到稀疏
| window | DSA PPL | ratio | 说明 |
|---|---|---|---|
| 128 | 14,629 | 1087x | ⚠️ 窗口过小，稀疏边界 bug（崩） |
| 256 | 32.10 | **2.385x** | ✅ 稀疏真生效，质量降但可用（省算力）|
| 512 | 13.45 | **1.000x** | 全连接（window≥Nk? 待查 Nk 取值）|
| 1024 | 13.45 | 1.000x | 全连接 |
| 2048 | 13.45 | 1.000x | 全连接 |

**full PPL = 13.4550**（max_len=2048）。

## 关键洞察
- **window=256 时 PPL 32.10（ratio 2.385x）** —— DSA 稀疏**真生效**，省算力换质量，**可用**。
- **window ≥ 文本长度（512+）→ ratio 1.000x** —— 但注意长文本 2048 时 window=512 仍 =full，说明 **`Nk<=window` 全连接判断可能用了 query 数而非 key 数**（待查：Nk 取值）。
- **window=128 崩**（14,629）—— 窗口过小，`_sasa_bool` 边界有 bug（需修：某些 query 看不到 key）。

## 待修/待查（明天）
1. **`Nk<=window` 全连接判断**：确认用 Nk（key 数）而非 Nq 触发；长文本 2048 时 window=512 应稀疏却 =full，说明判断或退化分支问题。
2. **window=128 边界 bug**：可能 `_sasa_bool` 对增量/边界处理有 query 看不到 key。
3. **细扫 window** 找甜点（256~512 之间，找到"PPL 可接受 + 最省算力"）。
4. **测 window=256 的省电/速度** vs full（CASB 核心"省电"证据）。

## 已加固（今天做完）
- `Nk<=window` 全连接（大帝）
- expand 用 Nq（不误用 Nk）
- 父层 mask 合并显式对齐 (B,H,Nq,Nk)（大帝的 (16)vs(2048) bug）
- `-65504` FP16 安全
- `use_cache=False`
- 退化分支用 `sdpa_attention_forward`（=full 无损）
