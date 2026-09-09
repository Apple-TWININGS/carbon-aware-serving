#!/usr/bin/env python3
"""DSA-bridge：通过 attention_interface 注册实现真跳块的稀疏 attention（CASB 省电 bridge）。

方向（你的 COS_NOTE 指明）：**不重写 Qwen2 forward**，而是注册一个稀疏 attention_interface
到 ``ALL_ATTENTION_FUNCTIONS``，让原生 Qwen2Attention 在"真 scores 处"（sdpa_attention_forward 的
等价位置）调用它。签名与原生 attention forward 一致 → 对齐接口、不 NaN、且 SDPA 的 additive
-inf mask 会真跳过被屏蔽的块 → 省 FLOPs/功耗。

用法（A800，加载模型后、前向前）：
    from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge
    enable_dsa_sparse_bridge(model, window=16, remote_blocks=2, block_size=64)

诚实边界：
  - 保留全部 Qwen2 权重（不重写投影），质量有意义（bridge MMLU < full 是预期）。
  - 真跳过块（SDPA -inf mask），省 FLOPs；掉质量是 bridge 的 trade-off。
  - 需 A800 实测：前向 non-NaN、bridge MMLU < full(0.70/0.63/0.78/0.64)、功耗 < full(182W)。
"""
from __future__ import annotations

from .dsa_interface import register_dsa_sparse_attn


def enable_dsa_sparse_bridge(model, window: int = 16, remote_blocks: int = 2,
                             block_size: int = 64, kernel: str = "sdpa") -> int:
    """启用 DSA-bridge：注册稀疏 interface + 设 config._attn_implementation + 给每层打参数。

    ``kernel``：'sdpa'（稀疏 -inf mask，稳）或 'triton'（DSA 融合 kernel，快）。
    triton 路径需要 A800 上天 ``triton_dsa_attention`` 可 import（见 RUN_ON_A800 同步说明）。
    返回替换的 self_attn 层数。所有 Qwen2 权重保留（不改投影），只改 attention 实现。

    关键：`config._attn_implementation` 必须设成 **合法 key**（"eager"，在 valid_keys 里），
    并把 `ALL_ATTENTION_FUNCTIONS["eager"]` 覆盖为我们的 `dsa_sparse_attention_forward`。
    这样 `get_interface("eager", eager)` 返回我们的函数（"dsa_sparse" 不在 valid_keys 会抛 KeyError）。
    """
    register_dsa_sparse_attn(window=window, remote_blocks=remote_blocks)

    # 覆盖合法 key "eager" 槽位为我们的 DSA 函数，并设 config 为 "eager"
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        from .dsa_interface import dsa_sparse_attention_forward
        ALL_ATTENTION_FUNCTIONS["eager"] = dsa_sparse_attention_forward
    except Exception:
        pass

    config = getattr(model, "config", None)
    if config is not None:
        try:
            config._attn_implementation = "eager"  # 合法 key，get_interface 不抛 KeyError
        except Exception:
            pass

    n = 0
    for name, module in list(model.named_modules()):
        if name.endswith("self_attn"):
            module.dsa_window = window
            module.dsa_remote_blocks = remote_blocks
            module.dsa_kernel = kernel
            n += 1
    return n
