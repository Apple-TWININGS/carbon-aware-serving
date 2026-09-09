#!/usr/bin/env python3
"""DSA-bridge：真跳过块的稀疏 attention，作为 CASB 的省电 bridge 实现。

设计：继承 Qwen2Attention（保留全部 Qwen2 权重/RoPE/GQA/掩码），仅把 forward 的
attention 计算换成"块 GEMM 稀疏 attention"（SASA 式：局部窗 + 路由远程），
**真跳过非选中块 → 省 FLOPs → 省功耗**（这是 CASB bridge 想要的，掉点换省电）。

复用你 DSA 项目的块稀疏引擎：block_sparse_attention（online softmax）与
build_sasa_mask（局部窗+路由远程），但改为从 Qwen2Attention 子类转发。

诚实边界：
  - 保留 Qwen2 权重（继承 -> 不随机初始化），质量有意义。
  - 真跳过块：mask 里非保留块不做 matmul（省 FLOPs），掉质量是 bridge 预期 trade-off。
  - 需在 A800 上验证：bridge MMLU（应 < full 0.699/0.63...）且功耗 < full 182W，且前向 non-NaN。
  依赖 torch + transformers（Qwen2 模块）。
"""
from __future__ import annotations

import math

import torch

try:
    from transformers.models.qwen2.modeling_qwen2 import (
        Qwen2Attention,
        apply_rotary_pos_emb,
        repeat_kv,
    )
except Exception as e:  # pragma: no cover
    raise ImportError(f"需要 transformers（Qwen2 模块）: {e}")

# 复用 DSA 项目的块稀疏引擎（若可用）
try:
    from casb.bridging.dsa_blocks import block_sparse_attention, build_sasa_mask  # noqa: F401
    _HAS_DSA_BLOCKS = True
except Exception:  # pragma: no cover
    _HAS_DSA_BLOCKS = False


class DSASparseQwen2Attention(Qwen2Attention):
    """Qwen2 权重 + 块稀疏 attention（真跳过块）。

    window：局部窗半径；remote_blocks：路由的远程块数；block_size：GEMM 块。
    """

    def __init__(self, config, layer_idx: int, window: int = 16,
                 remote_blocks: int = 2, block_size: int = 64):
        super().__init__(config, layer_idx)
        self.window = window
        self.remote_blocks = remote_blocks
        self.block_size = block_size

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        q = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)

        if self.num_key_value_groups > 1:
            k = repeat_kv(k, self.num_key_value_groups)
            v = repeat_kv(v, self.num_key_value_groups)

        N = q.shape[-2]
        scale = self.scaling if hasattr(self, "scaling") else 1.0 / math.sqrt(self.head_dim)

        # 块稀疏 mask（局部窗 + 路由远程 + 因果）。若块引擎不可用，退回原生 SDPA。
        if not _HAS_DSA_BLOCKS:
            return super().forward(hidden_states, position_embeddings, attention_mask,
                                   past_key_values, **kwargs)

        mask = build_sasa_mask(N, self.window, self.remote_blocks,
                               device=q.device, dtype=torch.float32)
        attn_out = block_sparse_attention(q, k, v, mask, block_size=self.block_size,
                                          scale=scale)  # (B,H,N,D)

        attn_output = attn_out.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, None


def replace_self_attn_dsa(model, window=16, remote_blocks=2, block_size=64):
    """把 model 所有 Qwen2 self_attn 替换为 DSASparseQwen2Attention。返回替换数。

    保留权重：先拷贝原 attn 的 q/k/v/o 投影权重到新层（继承 + 直接覆盖即可，因都是
    nn.Linear，直接赋值 weight）。
    """
    n = 0
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    config = getattr(model, "config")
    for name, module in list(model.named_modules()):
        if name.endswith("self_attn") and not isinstance(module, DSASparseQwen2Attention):
            layer_idx = getattr(module, "layer_idx", 0)
            new_attn = DSASparseQwen2Attention(config, layer_idx, window=window,
                                               remote_blocks=remote_blocks,
                                               block_size=block_size).to(dtype=dtype, device=device)
            # 拷贝原投影权重（保留 Qwen2 预训练权重，避免随机初始化 -> MMLU 无意义）
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(module, attr) and hasattr(new_attn, attr):
                    getattr(new_attn, attr).load_state_dict(getattr(module, attr).state_dict())
            parts = name.split(".")
            parent = model
            for p in parts[:-1]:
                parent = getattr(parent, p)
            setattr(parent, parts[-1], new_attn)
            n += 1
    return n
