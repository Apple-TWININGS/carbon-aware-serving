"""守卫 DSA 稀疏掩码的**几何语义**：远程块是 key 侧的带，不是 query 的整行。

存在理由（2026-09-18 实测事故）
------------------------------
`_sasa_bool` / `_sasa_mask` 里构造"远程块"的那一行写错了轴：

    remote = remote | (torch.abs(i - center) <= window)   # i 是 query 行索引
    #                        ^ 应该是 j（key 索引）

后果不是"稍微不精确"，而是**控制变量被彻底置换了**：在 Nq=Nk=2048、window=512、
remote_blocks=2 下，**2048 行里有 1364 行（行 513..1876）被整行放开成全因果注意力**，
keep_frac 从应有的 0.2192 涨到 0.4411。

于是 GPU 上量到的是这个：

    window=1024  logits cos vs full = -0.0405
    window=512                       = -0.0183
    window=256                       = -0.0205

**cos 与 window 几乎无关。** 一个与参数无关的性质不可能由该参数造成 —— 所以
"稀疏化让保真爆炸"这个结论**当时不成立**：真正主导的是那个与 window 无关的 bug，
调 window 从来不是控制变量。这条守卫把该语义钉死，防止再退化。

本文件的第二条纪律：**每条断言都要有反向对照**（本仓库房风）。只断言"现在是对的"，
无法区分"真的对"与"守卫根本没在查"。见 `test_invariant_catches_the_row_wise_bug`。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from casb.bridging.dsa_interface import _sasa_bool, dsa_sparse_attention_forward

N = 64
WINDOW = 8
REMOTE_BLOCKS = 2


def _centers(nk: int, remote_blocks: int) -> list[int]:
    step = max(1, nk // (remote_blocks + 1))
    return [(c * step) % nk for c in range(1, remote_blocks + 1)]


def _intended_keep(nq: int, nk: int, window: int, remote_blocks: int) -> np.ndarray:
    """按**语义**（不是按实现）独立重算应有的掩码：因果 ∧ (局部窗 ∨ 远程 key 带)。"""
    i = np.arange(nq)[:, None]
    j = np.arange(nk)[None, :]
    keep = (np.abs(i - j) <= window)
    for c in _centers(nk, remote_blocks):
        keep = keep | (np.abs(j - c) <= window)          # ← j：key 侧
    return keep & (i >= j)


def _row_wise_keep(nq: int, nk: int, window: int, remote_blocks: int) -> np.ndarray:
    """**旧（错）实现**：remote 拿 query 行索引 i 去比 center。反向对照用。"""
    i = np.arange(nq)[:, None]
    j = np.arange(nk)[None, :]
    keep = (np.abs(i - j) <= window)
    for c in _centers(nk, remote_blocks):
        keep = keep | (np.abs(i - c) <= window)          # ← i：query 行（bug）
    return keep & (i >= j)


def _as_np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy()


def test_mask_matches_the_intended_geometry() -> None:
    """实现必须与独立重算的语义逐元素相等（不只是 keep_frac 相等）。"""
    got = _as_np(_sasa_bool(N, N, WINDOW, REMOTE_BLOCKS, device=torch.device("cpu")))
    want = _intended_keep(N, N, WINDOW, REMOTE_BLOCKS)
    assert got.shape == (N, N)
    assert got.dtype == np.bool_
    diff = int(np.logical_xor(got, want).sum())
    assert diff == 0, (
        f"掩码与语义不符，{diff}/{N * N} 个元素不同。"
        f"最可能的原因：远程块又写成了 query 行索引 i 而不是 key 索引 j。")


def test_no_query_row_is_silently_opened_to_full_causal() -> None:
    """不许有任何一行被"顺手放开"成完整因果注意力（旧 bug 的签名）。

    这是那次事故最直接的指纹：旧实现下 Nq=Nk=2048、window=512 时有 1364 行
    keep 数等于 i+1（= 全因果），而这些行本不该看到那么远。
    """
    keep = _as_np(_sasa_bool(N, N, WINDOW, REMOTE_BLOCKS, device=torch.device("cpu")))
    counts = keep.sum(axis=1)
    full_causal = np.array([i + 1 for i in range(N)])
    opened = np.flatnonzero(counts == full_causal)
    # 允许"窗口本来就够覆盖到 0"的那些行（i <= window 时局部窗已含全部因果）
    opened_beyond_window = [int(i) for i in opened if i > WINDOW]
    assert not opened_beyond_window, (
        f"这些行被整行放开成全因果（旧 bug 的签名）：{opened_beyond_window[:10]}…")


def test_window_only_mask_matches_analytic_keep_frac() -> None:
    """remote_blocks=0 时必须退化成**纯窗口**，且 keep_frac 等于解析值。

    解析值：Σ_i [min(i, w) + 1] / N²。
    """
    keep = _as_np(_sasa_bool(N, N, WINDOW, 0, device=torch.device("cpu")))
    got = float(keep.mean())
    want = sum(min(i, WINDOW) + 1 for i in range(N)) / (N * N)
    assert got == pytest.approx(want), f"纯窗口 keep_frac 应为 {want:.4f}，实测 {got:.4f}"


def test_remote_blocks_zero_is_actually_zero() -> None:
    """`0` 必须真的是 0：远程开关不能被 `or` 之类的写法静默改回默认值。

    事故：`int(getattr(module, "dsa_remote_blocks", 2) or 2)` 里 `0 or 2 == 2`，
    于是传 0 想关掉远程块，实际仍是 2 —— 而且两次运行的输出**逐位相同**，
    足以让一次证伪实验静默失效。
    """
    off = _as_np(_sasa_bool(N, N, WINDOW, 0, device=torch.device("cpu")))
    on = _as_np(_sasa_bool(N, N, WINDOW, REMOTE_BLOCKS, device=torch.device("cpu")))
    assert not np.array_equal(off, on), (
        "remote_blocks=0 与 remote_blocks=2 产出相同掩码 —— 远程开关没生效，"
        "A/B 实验会静默失效。")


def test_invariant_catches_the_row_wise_bug() -> None:
    """**反向对照**：旧实现必须被上面那条几何断言抓出来。

    否则"全部通过"可能只是因为守卫没在查（例如 N 太小、window 太大、
    或断言写成了永真式）。
    """
    bad = _row_wise_keep(N, N, WINDOW, REMOTE_BLOCKS)
    want = _intended_keep(N, N, WINDOW, REMOTE_BLOCKS)
    diff = int(np.logical_xor(bad, want).sum())
    assert diff > 0, (
        "反向对照失效：旧的行式实现竟然与语义一致 —— 说明这个用例根本区分不出两者。")

    counts = bad.sum(axis=1)
    full_causal = np.array([i + 1 for i in range(N)])
    opened = [int(i) for i in np.flatnonzero(counts == full_causal)
              if i > WINDOW]
    assert opened, "反向对照失效：旧实现应至少有一行被整行放开成全因果。"


class _StubAttn(torch.nn.Module):
    """只提供接口读的两个属性，避免本测试依赖 transformers / Qwen2。"""

    def __init__(self, window: int, remote_blocks: int) -> None:
        super().__init__()
        self.training = False
        self.dsa_window = window
        self.dsa_remote_blocks = remote_blocks


def test_attention_interface_returns_the_contract_shape() -> None:
    """接口必须返回 (B, N, H, D)，而不是 SDPA 原生的 (B, H, N, D)。

    事故（2026-09-18，被误读为"稀疏化让保真爆炸"的真根因）
    ------------------------------------------------------
    本函数原先直接 `return out, None`（SDPA 给的是 (B,H,N,D)）。调用方随后
    `reshape(B, N, -1)` —— **元素总数恰好相等**（H*N*D == N*H*D），所以**不报错**，
    只是把 (H, N, D) 当成 (N, H*D)：**token 轴与 head 轴被静默交换**。

    GPU 上的表现正是那次困惑：logits cos ≈ −0.02~−0.05，**且与 window 无关** ——
    因为轴已经串了，掩码怎么调都不起作用。把掩码验证成"逐位等于完整因果掩码"
    （keep_frac 0.500244、全因果行占比 1.0）之后 cos 仍然只有 −0.0405，才把矛头
    从"稀疏不可行"转到这个形状契约上。
    """
    b, nq, nk, h, kvh, d = 1, 16, 16, 4, 2, 8
    stub = _StubAttn(window=4, remote_blocks=0)          # window < Nk ⇒ 走稀疏分支
    q = torch.randn(b, h, nq, d)
    k = torch.randn(b, kvh, nk, d)
    v = torch.randn(b, kvh, nk, d)

    out, _ = dsa_sparse_attention_forward(stub, q, k, v, None, 0.0, d ** -0.5, None)
    assert out.shape == (b, nq, h, d), (
        f"接口必须返回 (B,N,H,D)={(b, nq, h, d)}，实际 {tuple(out.shape)} —— "
        f"少了 `transpose(1, 2)`，调用方的 reshape 会静默交换 token/head 轴。")


def test_wrong_shape_degenerates_silently() -> None:
    """**反向对照**：证明少那一步 `transpose` 是**静默**的，不会抛异常。

    否则上面那条断言可能只是在拦一个本来就会崩的写法 —— 而这次事故的要害正是
    "不崩、不报错、数字看起来完全合法"，所以必须把"静默"这件事本身钉住。
    """
    b, nq, nk, h, kvh, d = 1, 16, 16, 4, 2, 8
    import torch.nn.functional as F

    raw = F.scaled_dot_product_attention(torch.randn(b, h, nq, d),
                                         torch.randn(b, h, nk, d),
                                         torch.randn(b, h, nk, d))
    assert raw.shape == (b, h, nq, d), "SDPA 原生应为 (B,H,N,D)"

    shaped = raw.reshape(b, nq, -1)                      # 调用方的 reshape
    assert shaped.shape == (b, nq, h * d), (
        "元素总数相等 ⇒ reshape 不报错，这正是该 bug 静默的原因")

    correct = raw.transpose(1, 2).reshape(b, nq, h * d)
    assert not torch.equal(shaped, correct), (
        "若两者相等则本用例区分不出对错，反向对照失效")
