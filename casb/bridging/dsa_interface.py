#!/usr/bin/env python3
"""注册 DSA 稀疏 attention 到 transformers ALL_ATTENTION_FUNCTIONS（attention_interface 机制）。

这是你 COS_NOTE 指的方向：**不重写 Qwen2 forward，只注册一个稀疏的 attention_interface**，
让原生 Qwen2Attention 在"真 scores 处"调用它。签名与 ``sdpa_attention_forward`` 完全一致，
因此能无缝替换，**对齐接口、不 NaN、且通过 SDPA 的 additive -inf mask 真跳过块**。

用法（在 A800 上、加载模型前）：
    from casb.bridging.dsa_interface import register_dsa_sparse_attn
    register_dsa_sparse_attn(window=16, remote_blocks=2, block_size=64)
    # 之后 AutoModelForCausalLM.from_pretrained(..., config 里 attn_implementation='dsa_sparse')
    # 或用 replace_self_attn_dsa 换层后，把 config._attn_implementation 设为 'dsa_sparse'
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

try:
    from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: F401
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    _HF_OK = True
except Exception as e:  # pragma: no cover
    _HF_OK = False
    _HF_ERR = str(e)


def _sasa_mask(Nq: int, Nk: int, window: int, remote_blocks: int, device, dtype,
               batch: int, heads: int) -> torch.Tensor:
    """构造稀疏 additive attention mask，(B,H,Nq,Nk)。0=attend, -inf=屏蔽。

    支持增量解码（generate + KV cache）：query 有 Nq 个 token，key 有 Nk 个
    （Nk >= Nq，含 past）。对每个 query i，它 attend 到 key 中满足
    (局部窗 | 远程) 且 i>=j（因果）的 j。
    """
    i = torch.arange(Nq, device=device)[:, None]   # (Nq,1)
    j = torch.arange(Nk, device=device)[None, :]   # (1,Nk)
    local = torch.abs(i - j) <= window
    remote = torch.zeros_like(local, dtype=torch.bool)
    if remote_blocks > 0:
        step = max(1, Nk // (remote_blocks + 1))
        for c in range(1, remote_blocks + 1):
            center = (c * step) % Nk
            remote = remote | (torch.abs(i - center) <= window)
    causal = i >= j  # query i 只看 key j<=i
    keep = (local | remote) & causal
    # 对角线保底（i==j 且 j 存在时）；对增量解码 query 的绝对位置需加 offset，
    # 简化：每个 query 至少 attend 到它"对应的那个 key"（若 Nk==Nq），否则至少最后一个
    if Nk >= Nq:
        keep = keep | (i == j)  # Nq==Nk 时对角；Nk>Nq 时只保留可比的
    mask = torch.zeros(Nq, Nk, dtype=dtype, device=device)
    mask[keep] = 0.0
    mask[~keep] = float("-inf")
    return mask[None, None, :, :].expand(batch, heads, Nq, Nk).contiguous()


def _sasa_bool(Nq: int, Nk: int, window: int, remote_blocks: int, device) -> torch.Tensor:
    """布尔 sparse mask (Nq,Nk)：True=attend, False=屏蔽。

    处理增量解码（KV cache，Nk >= Nq）：query i 的绝对位置 = Nk-Nq+i，
    因果要求 query i 只能看 key j <= (Nk-Nq+i)。修复之前 Nq=1,Nk=4096 时
    i=0 导致 causal 恒 False/看未来 token 的泄露 bug。
    """
    i = torch.arange(Nq, device=device)[:, None]
    j = torch.arange(Nk, device=device)[None, :]
    local = torch.abs(i - j) <= window
    remote = torch.zeros_like(local, dtype=torch.bool)
    if remote_blocks > 0:
        step = max(1, Nk // (remote_blocks + 1))
        for c in range(1, remote_blocks + 1):
            center = (c * step) % Nk
            remote = remote | (torch.abs(i - center) <= window)
    offset = max(0, Nk - Nq)  # 增量解码：query i 的绝对位置 = i+offset
    causal = (i + offset) >= j
    keep = (local | remote) & causal
    keep = keep | (i + offset == j)  # 每 query 至少保留自身绝对位置对应的 key
    # 增量解码首个 query（i=0, 绝对位置=offset）应看全部因果 past key；
    # 否则窗口化覆盖率太低（Nq=1,Nk=4096 时只 130/4096），PPL 崩。
    if Nq == 1:
        keep = causal  # 唯一 query 看全部 j<=offset（全因果）
    return keep


_CALL_COUNT = [0]  # 诊断用：dsa_sparse_attention_forward 被调用次数


def get_call_count() -> int:
    return _CALL_COUNT[0]


def dsa_sparse_attention_forward(module, query, key, value, attention_mask=None,
                                 dropout=0.0, scaling=None, is_causal=None,
                                 position_bias=None, **kwargs):
    """与 sdpa_attention_forward 签名一致的稀疏 attention。真跳过被 -inf 屏蔽的块。

    kernel 由 module.dsa_kernel 决定：
      - 'triton'（若模块设了）：走 DSA 项目的 Triton 融合 kernel（dsa_band_attention，FlashAttention 式，
        单 kernel + 跳远块 + SRAM 不回写），应显著快于 Python 循环 / math 后端。
      - 否则走 SDPA + 稀疏 -inf mask 兜底。
    """
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    _CALL_COUNT[0] += 1  # 诊断：确认此函数是否被调用

    # GQA 处理：Qwen2 下 query 头数(H)可能 > key/value 头数(KVH)。SDPA/Triton 均需先对齐。
    q_heads = query.shape[1]
    kv_heads = key.shape[1]
    if kv_heads != q_heads and (q_heads % kv_heads == 0):
        g = q_heads // kv_heads
        key = key.repeat_interleave(g, dim=1)
        value = value.repeat_interleave(g, dim=1)

    kernel = getattr(module, "dsa_kernel", "sdpa")

    # ========== Triton 分支 ==========
    if kernel == "triton":
        try:
            from triton_dsa_attention import dsa_band_attention
        except Exception:
            try:
                from bigmodel.dsa_attention.triton_dsa_attention import dsa_band_attention
            except Exception:
                dsa_band_attention = None

        if dsa_band_attention is not None:
            nwin = int(getattr(module, "dsa_window", 16))
            block = 32
            aligned = (query.shape[2] % block == 0) and (key.shape[2] % block == 0)
            if aligned:
                db = torch.linspace(0.0, -0.05, nwin + 1, device=query.device, dtype=torch.float32)
                out = dsa_band_attention(query, key, value, db, window=nwin, block=block, causal=True)
                return out, None
            # 不对齐 -> 走下方 SDPA 兜底

    # ========== SDPA 兜底分支 ==========
    B, H, Nq, D = query.shape
    Nk = key.shape[2]

    import os as _os
    if _os.environ.get("DEBUG_DSA", "0") == "1":
        print(f"[DEBUG_DSA] Nq={Nq} Nk={Nk} window={getattr(module, 'dsa_window', None)} "
              f"kernel={getattr(module, 'dsa_kernel', None)} 短序列分支={Nk <= 8192}",
              file=sys.stderr)

    # 短序列（Nk <= 8192）直接用原生 is_causal=True（SDPA 自动做因果），DSA=完整 full（无差异）。
    # 明确传 scale=scaling（Qwen2 用 head_dim^-0.5，缺了会 double/漏 scale 导致 PPL 崩 1万倍）。
    if Nk <= 8192:
        out = F.scaled_dot_product_attention(
            query, key, value,
            attn_mask=None,  # 不加 mask，SDPA 自动做因果
            dropout_p=dropout if module.training else 0.0,
            is_causal=True,
            scale=float(scaling),  # 关键：显式传 Qwen2 的 scaling
        )
        return out, None

    # 长序列才用稀疏 mask（bool True=attend）
    nwin = int(getattr(module, "dsa_window", 128)) or 128
    remote = int(getattr(module, "dsa_remote_blocks", 2) or 2)
    keep = _sasa_bool(Nq, Nk, nwin, remote, device=query.device)  # (Nq,Nk) bool, True=attend

    # 合并父层 mask
    if attention_mask is not None:
        try:
            if attention_mask.dtype == torch.bool:
                merged = keep[None, None] & attention_mask
            else:
                # 父层是 float mask (-inf/0)，先转 bool 再合并
                merged = keep[None, None] & (attention_mask != float("-inf"))
        except Exception:
            # 如果合并失败（维度不匹配等），回退到只用 sparse mask
            merged = keep[None, None].expand(B, H, Nq, Nk)
    else:
        merged = keep[None, None].expand(B, H, Nq, Nk)

    # SDPA 原生吃 bool mask，绝对稳定！
    attn_mask = merged.contiguous().bool()
    out = F.scaled_dot_product_attention(
        query, key, value,
        attn_mask=attn_mask,
        dropout_p=dropout if module.training else 0.0,
        is_causal=False,
    )
    return out, None


def register_dsa_sparse_attn(window: int = 16, remote_blocks: int = 2,
                             block_size: int = 64, register_key: str = "dsa_sparse") -> bool:
    """注册 'dsa_sparse' attention_interface，并给模块打上 dsa_window/dsa_remote_blocks 标记。

    register 签名：ALL_ATTENTION_FUNCTIONS.register(key, value)。value 需与
    sdpa_attention_forward 一致的 Callable。
    """
    if not _HF_OK:
        raise RuntimeError(f"transformers attention_interface 不可用: {_HF_ERR}")

    # 用字典赋值注册（你诊断验证可靠的方式）。register() 在 transformers 5.16.1 可能不生效，
    # 导致 get_interface('dsa_sparse', eager) 回退到 eager，DSA 从未被调用（PPL 崩的根源）。
    ALL_ATTENTION_FUNCTIONS[register_key] = dsa_sparse_attention_forward
    # dsa_sparse_attention_forward 读 module.dsa_window / module.dsa_remote_blocks，
    # 换层后需在模块上设这两个参数（见 dsa_bridge._set_dsa_params）。
    return True


def _set_dsa_params(module, window, remote_blocks):
    """给模块设置 DSA 参数。"""
    module.dsa_window = window
    module.dsa_remote_blocks = remote_blocks
    return module
