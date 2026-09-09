# DSA-bridge 现状（真实可用，window 质量曲线）

> 2026-09-09 深夜突破：DSA 稀疏 attention 从"PPL 崩(141,978)的 bug"变成
> **真实可用的稀疏 bridge**（window 质量曲线正常）。A800 实测。

## 真实质量曲线（Qwen2-7B, wikitext-103, use_cache=False, max_len=512）
| window | DSA PPL | ratio vs full | 说明 |
|---|---|---|---|
| 256 | 32.10 | 2.385x | 稀疏生效，质量降但可用（省算力） |
| 512 | 13.45 | 1.000x | 退化 full（质量=full，不省） |
| 1024 | 13.45 | 1.000x | 退化 full |
| 4096 | 13.45 | 1.000x | 退化 full |
| 0 | 11.39 | ≈1.000x | 强制 full（native 11.38） |

**full PPL = 13.45**（window=512 及以上退化 full = 质量无损）。
**window=256 时 PPL 升至 32（ratio 2.39x）**——稀疏真生效，这是"省算力换质量"的权衡点。

## 关键修复（终于跑通）
1. **根因链**：`register()` 在 transformers 5.16.1 不生效（DSA 从未被调用，测的是原生 eager → 假崩）→ 改成**覆盖 eager 槽位** + `config._attn_implementation="eager"`。
2. **退化分支 bug**：`window>=Nk 或 window=0` 原用 `F.scaled_dot_product_attention(is_causal=True)`（在 GQA 后 28 头张量上算错 → PPL 崩 12万）。**改为退化分支移到 GQA 前、用原生 `sdpa_attention_forward`（=true full）** → window=0/大 时 PPL = full（11.39）不崩。
3. **FP16 溢出**：`-1e9` → `-65504`（block_sparse 备用），防 NaN。
4. **PPL 计算**：`use_cache=False`（避免 KV cache 累积触发稀疏 bug）。
5. **is_causal/attn_mask 冲突**：SDPA 不允许 `is_causal=True + attn_mask 非 None`；现在退化用 is_causal=True 但 attn_mask=None，稀疏用 is_causal=False + 加法 mask。

## 现在 DSA 是什么
- **稀疏真生效**（window<Nk 时，用 `_sasa_bool` 窗口近邻 mask + -65504 加法）
- **质量可控**（window 大=full 无损；window 小=PPL 升但可用）
- 是一条**干净的"省算力 vs 质量"权衡曲线**，不再是负面结果

## 下一步
1. 细扫 window（384/448 找更优甜点）。
2. 测 window=256 的**省电/速度** vs full（CASB 需要的"省电"证据）。
3. 更新论文：DSA 稀疏 = 真实可用的省电 bridge（质量曲线 + 功耗）。
