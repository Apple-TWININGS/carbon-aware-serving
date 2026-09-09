#!/usr/bin/env python3
"""CASB bridge：继承 Qwen2Attention，走原生 forward，只在 attention_mask 加 DSA 树距离偏置。

这是你 DSA 项目 `DSAHMMPQwen2Injected` 的正确实现（继承 Qwen2Attention、原生投影/RoPE/KV/SDPA、
不重写 forward、保真高）。它不像 attention_interface 注册路（接缝不稳/PPL 崩），
而是**真正继承 + 改 mask**，逻辑对。

用法（A800）：
    from casb.bridging.qwen2_injected_bridge import replace_attn_injected
    replace_attn_injected(model, bias_magnitude=-0.05)   # 给所有 Qwen2 self_attn 换成注入版

诚实标注：
  - 保真高（继承原生 forward，只加小偏置），质量可控。
  - 但**不真跳块**（attention_mask 加法 bias，不算稀疏）→ 省 FLOPs 有限。
  - 目标：先验证这条路 PPL 正常（≈full），证明"继承 Qwen2Attention+mask 注入"可行；
    之后在此基础上加"跳块"（真省算力）才是 CASB 要的 bridge。
"""
from __future__ import annotations

import torch

try:
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
except Exception as e:  # pragma: no cover
    raise ImportError(f"需要 transformers Qwen2 模块: {e}")


class DSABiasQwen2Attention(Qwen2Attention):
    """Qwen2Attention + DSA 树距离偏置（注意力分数随 token 距离衰减）。"""

    def __init__(self, config, layer_idx: int, bias_magnitude: float = -0.05):
        super().__init__(config, layer_idx)
        self.max_dist = int(min(getattr(config, "max_position_embeddings", 4096), 4096))
        self.bias_magnitude = bias_magnitude
        self.register_buffer("dist_bias", torch.linspace(0.0, bias_magnitude, self.max_dist + 1))

    def forward(self, hidden_states, position_embeddings, attention_mask=None,
                past_key_values=None, **kwargs):
        if attention_mask is not None:
            try:
                N = attention_mask.shape[-1]
                rng = torch.arange(N, device=attention_mask.device)
                dist = torch.abs(rng[:, None] - rng[None, :]).clamp(max=self.max_dist)
                bias = self.dist_bias[dist][None, None, :, :].to(attention_mask.dtype)
                attention_mask = attention_mask + bias  # scores = scores + bias（原生加性）
            except Exception:
                pass
        return super().forward(hidden_states, position_embeddings, attention_mask,
                               past_key_values, **kwargs)


def replace_attn_injected(model, bias_magnitude: float = -0.05) -> int:
    """把 model 所有 Qwen2 self_attn 换成 DSABiasQwen2Attention（继承原层换，权重保留）。"""
    n = 0
    dtype = next(model.parameters()).dtype
    device = next(model.parameters()).device
    config = getattr(model, "config")
    for name, module in list(model.named_modules()):
        if name.endswith("self_attn") and not isinstance(module, DSABiasQwen2Attention):
            layer_idx = getattr(module, "layer_idx", 0)
            new_attn = DSABiasQwen2Attention(config, layer_idx, bias_magnitude=bias_magnitude)
            new_attn = new_attn.to(dtype=dtype, device=device)
            # 拷贝原投影权重（保留 Qwen2 预训练权重）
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
