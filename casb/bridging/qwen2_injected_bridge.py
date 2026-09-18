#!/usr/bin/env python3
"""CASB bridge：继承 Qwen2Attention，试图在 attention_mask 上加 DSA 树距离偏置。

⚠️ **本模块的偏置在 transformers 5.x 上从未生效过（2026-09-18 实测，已更正确认）**
------------------------------------------------------------------------------
`DSABiasQwen2Attention.forward` 只在 `attention_mask is not None` 时加偏置：

    if attention_mask is not None:
        attention_mask = attention_mask + bias

而实测（`dsa_iface_live.json`，Qwen2.5-1.5B / 7B、transformers 5.16.1 与 5.17.0 两版）
显示：**attention 接口收到的第 5 个位置参数 `attention_mask` 在全部 28 层都是 `None`**
（sdpa 因果路径由内核自带 `is_causal` 表达，父层不再构造加法掩码）。
⇒ **那个 `if` 分支从来没进过，树距离偏置一次都没加上去。**

这与邻库 DSA-HMMP 的缺陷 A8 是**同一个病的两个变种**：A8 是"加了一个逐位惰性的东西"
（深度差在平衡树上恒为 0 ⇒ 整行常数 ⇒ 实测 `0.000e+00`），本模块是"压根没加"。
两者都**不会报错、不会崩、数字看起来很合法**。

正确的落点与可用的定义
----------------------
树距离偏置必须加在**真正的 scores 处**，即 attention interface
（`dsa_interface.dsa_sparse_attention_forward` 里的加性掩码），而不是父层传下来的 mask。
两个定义的**可证伪**实现见 `casb/bridging/tree_distance.py`：
`tree_metric_common_ancestor`（有效）与 `tree_metric_depth_difference`（A8 缺陷，留作靶子），
配套守卫 `tests/test_tree_distance_not_inert.py`（含反向对照与效应量判据）。

⚠️ 但**修好定义本身不足以让先验有用**（DSA-HMMP 明确记录：效应仍随 N 下降）。
本模块保留原样仅作为**该失效模式的存档**，不要在未重测质量前启用它。

用法（A800）：
    from casb.bridging.qwen2_injected_bridge import replace_attn_injected
    replace_attn_injected(model, bias_magnitude=-0.05)   # 给所有 Qwen2 self_attn 换成注入版

诚实标注：
  - 继承原生 forward，接口对齐，**但偏置不生效**（见上）。
  - 且**不真跳块**（attention_mask 加法 bias，不算稀疏）→ 省 FLOPs 为零。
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
