# DSA-bridge 基线（DSA = full，ratio 1.000）—— 加稀疏前的基准

## 现状（已验证，A800 实测）
- `dsa_sparse_attention_forward` 当前 = **`sdpa_attention_forward` 直调**（原生 Qwen2 attention），
  即 **DSA = full**（不做任何稀疏裁剪）。
- A800 实测：`Full PPL = 13.4639`，`DSA PPL = 13.4639`，`ratio = 1.000x`（质量完全一致，无崩）。
- 逐文本 loss 正常（`Text0 7.04 / Text1 2.30 / ... / 平均 2.43`），无 NaN。

## 这解决了什么（关键进展）
之前 DSA 短序列 PPL 崩到 141,978/124,302，根因是 **FP16 溢出 + attn_mask/is_causal 冲突 + 注册 KeyError**。
现在 `dsa_sparse_attention_forward` 直调 `sdpa_attention_forward`（原生），**PPL 崩完全解决**，DSA = full 质量。

## 关键修复（都已在 repo）
1. `dsa_sparse_attention_forward`：直调 `sdpa_attention_forward`（= full，质量无损）。
2. `dsa_bridge.enable_dsa_sparse_bridge`：覆盖合法 key `"eager"` 槽位 + `config._attn_implementation="eager"`
   （绕开 `get_interface("dsa_sparse")` 的 KeyError，因为 `dsa_sparse` 不在 valid_keys）。
3. `dsa_blocks.block_sparse_attention`：`-1e9` → `-65504`（FP16 安全，防溢出 NaN）—— 备用（当前 DSA 不走它）。

## 下一步（慢慢加稀疏）
- **目标**：在"质量 = full"的基础上，**加回稀疏 mask**（让部分远距离 key 被屏蔽）→ 省 FLOPs/功耗，质量可控。
- **策略**：先从**小 window 稀疏**开始（如 window=512/1024），看质量退化（PPL 上升幅度）与省算力权衡。
- **红线**：window 不能太小（否则 PPL 崩，回到之前的坑）；找一个"PPL 略高但省算力明显"的甜点。

## 基线 tag
`git tag dsa-full-baseline`（当前提交，DSA=full ratio 1.000）。
