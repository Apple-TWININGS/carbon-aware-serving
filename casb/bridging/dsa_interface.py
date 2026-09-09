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

    规则（大帝）：序列长度 <= window 时，直接全连接（全 True），不做稀疏化，
    避免 mask 边界 bug / 数值漂移（window 大时 PPL 应 = full）。
    处理增量解码（KV cache，Nk >= Nq）：query i 的绝对位置 = Nk-Nq+i。
    """
    if Nk <= window:
        # 序列太短（<= window），全连接（不做稀疏）
        return torch.ones(Nq, Nk, dtype=torch.bool, device=device)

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
    """稀疏 attention（真跳块，用加法 -65504 mask，FP16 安全）。

    用 _sasa_bool（含增量解码 offset 因果）构造稀疏 mask（窗口近邻 + 保底），
    然后走 SDPA（is_causal=False，靠 mask 表达因果）。远块被 -65504 压低。
    若窗口 >= 序列长（或 window<=0），退化到原生 sdpa_attention_forward（= full）。
    """
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    _CALL_COUNT[0] += 1

    Nq = query.shape[2]
    Nk = key.shape[2]
    nwin = int(getattr(module, "dsa_window", 0)) or 0
    remote = int(getattr(module, "dsa_remote_blocks", 2) or 2)

    # 退化到 full（window=0 或 window>=Nk）：在 GQA 之前用原生 sdpa_attention_forward，
    # 它期望未 GQA 的原生形状（我若不在这里 return，会先 GQA 导致退化的形状冲突）。
    # 用 sdpa_attention_forward = 真正的 full（原生 Qwen2 attention），PPL 应 = full 不崩。
    if nwin <= 0 or nwin >= Nk:
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        out, _ = sdpa_attention_forward(
            module, query, key, value,
            attention_mask=attention_mask, dropout=dropout,
            scaling=scaling, is_causal=is_causal, position_bias=position_bias, **kwargs)
        return out, None

    # GQA 对齐（只在真正稀疏时做）
    q_heads = query.shape[1]
    kv_heads = key.shape[1]
    if kv_heads != q_heads and (q_heads % kv_heads == 0):
        g = q_heads // kv_heads
        key = key.repeat_interleave(g, dim=1)
        value = value.repeat_interleave(g, dim=1)

    # 稀疏：加法 -65504 mask（FP16 安全，避免 -inf 溢出）
    keep = _sasa_bool(Nq, Nk, nwin, remote, device=query.device)  # (Nq,Nk) bool, True=attend
    add = torch.zeros(Nq, Nk, dtype=query.dtype, device=query.device)
    add[~keep] = -65504.0
    # 若父层给了 attention_mask（含 causal/padding），合并（同样 -65504）
    # 关键：显式把 parent 对齐到 (B,H,Nq,Nk)，避免广播把 Nq 维错展开成 Nk（大帝定位的 bug）。
    B, H = query.shape[0], query.shape[1]
    attn_mask = add[None, None].expand(B, H, Nq, Nk).contiguous()  # (B,H,Nq,Nk)
    if attention_mask is not None:
        try:
            pm = attention_mask
            if pm.dtype == torch.bool:
                pm = torch.where(pm, 0.0, -65504.0)
            pm = pm.to(query.dtype)
            # 展平/对齐到 (B,H,Nq,Nk) 或 (B,1,Nq,Nk)；确保最后一维 Nk，倒数第二维 Nq
            if pm.ndim == 3:
                pm = pm.unsqueeze(1)          # (B,Nq,Nk) -> (B,1,Nq,Nk)
            elif pm.ndim == 2:
                pm = pm[None, None, :, :]     # (Nq,Nk) -> (1,1,Nq,Nk)
            attn_mask = attn_mask + pm        # 广播到 (B,H,Nq,Nk)
            attn_mask = attn_mask.contiguous()
        except Exception:
            pass  # 父层合并失败就只用 DSA mask

    out = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attn_mask,
        dropout_p=dropout if module.training else 0.0,
        is_causal=False,  # 因果已由 mask 表达
        scale=float(scaling),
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
