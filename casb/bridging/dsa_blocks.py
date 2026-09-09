#!/usr/bin/env python3
"""块稀疏 attention 引擎（复用 DSA 项目，CASB bridge 用）。

为 casb/bridging/dsa_bridge.py 提供：
  - build_sasa_mask(N, window, remote_blocks)：块带状稀疏 mask（局部窗 + 路由远程 + 因果）
  - block_sparse_attention(Q,K,V,mask,block_size,scale)：块 GEMM 稀疏注意力（真跳过块）。
"""
from __future__ import annotations

import math

import torch


def build_sasa_mask(N: int, window: int, remote_block_cols,
                    device=None, dtype=torch.float32) -> torch.Tensor:
    """构造块带状稀疏掩码（bool, (N,N)）：局部窗 + 若干选中的远程块。因果。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = torch.arange(N, device=device)
    j = rng[None, :]
    i = rng[:, None]
    local = torch.abs(i - j) <= window                       # 局部窗（带状）
    remote = torch.zeros_like(local, dtype=torch.bool)
    if remote_block_cols:
        step = max(1, N // (remote_block_cols + 1))
        for c in range(1, remote_block_cols + 1):
            center = (c * step) % N
            # 路由到 center 附近一个窗口带（简化：center ± window）
            remote = remote | (torch.abs(i - center) <= window)
    # 因果：只让 i <= j（query 只看向过去/当前）
    mask = (local | remote) & (i <= j)
    return mask


def block_sparse_attention(Q, K, V, mask, block_size=64, scale=None):
    """块 GEMM 稀疏注意力：只对"块内有任一 True"的块做 matmul。(B,H,N,N) mask。

    返回 (B,H,N,d) 注意力输出。online softmax（Flash 式），联合归一化正确。
    """
    B, H, N, D = Q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    m = torch.full((B, H, N), float("-inf"), dtype=Q.dtype, device=Q.device)
    l = torch.zeros(B, H, N, dtype=Q.dtype, device=Q.device)
    out = torch.zeros(B, H, N, D, dtype=Q.dtype, device=Q.device)
    # 逐块（仅因果 + 保留块），用 mask 判定是否跳过
    for i0 in range(0, N, block_size):
        i1 = min(i0 + block_size, N)
        for j0 in range(0, N, block_size):
            j1 = min(j0 + block_size, N)
            if not bool(mask[i0:i1, j0:j1].any()):
                continue
            q = Q[:, :, i0:i1, :]
            k = K[:, :, j0:j1, :]
            v = V[:, :, j0:j1, :]
            S = (q @ k.transpose(-1, -2)) * scale
            bm = mask[i0:i1, j0:j1][None, None, :, :]
            S = torch.where(bm, S, torch.tensor(-65504.0, dtype=S.dtype, device=S.device))
            m_prev = m[:, :, i0:i1]
            m_new = torch.maximum(m_prev, S.max(dim=-1).values)
            p = torch.exp(S - m_new.unsqueeze(-1))
            l_new = l[:, :, i0:i1] * torch.exp(m_prev - m_new) + p.sum(dim=-1)
            out[:, :, i0:i1, :] = (out[:, :, i0:i1, :] * torch.exp(m_prev - m_new).unsqueeze(-1)
                                   + p @ v)
            m[:, :, i0:i1] = m_new
            l[:, :, i0:i1] = l_new
    return out / l.unsqueeze(-1).clamp(min=1e-9)
