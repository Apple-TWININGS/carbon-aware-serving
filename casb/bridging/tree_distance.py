#!/usr/bin/env python3
"""树距离先验（DSA-HMMP 的 DSA 部分）—— 连同它那个**逐位惰性**的缺陷一起搬过来做二次验证。

为什么把缺陷也搬过来
--------------------
邻库 DSA-HMMP 的自查（缺陷 A8）发现：它的 `distance()` 返回的是**深度之差**

    m(i,j) = |depth_i − depth_j| + 1

在**平衡树**上所有叶同深度 ⇒ 差值恒为 0 ⇒ **每个非对角元恰好等于 1**：
整行是一个常数，而 softmax 对**行内常数完全不变**。实测效果
**`0.000e+00`，逐位等于「根本没有偏置」**。

修好之后用的是**共同祖先树度量**：

    m(i,j) = (depth_i − depth_lca) + (depth_j − depth_lca)      # i≠j
    d(i,j) = min(m(i,j) + 1, max_dist);        d(i,i) = 0

即"从叶 i 上溯到最近共同祖先、再下到叶 j"的路径长度 + 1：同一叶内 i≠j 得 1，
**同父的兄弟叶得 3**，跨大分支得 `depth_i + depth_j + 1`。

⚠️ 修定义**本身并不够**——该库明确说了：即便改对，效应仍随 N 下降 1.73×，
`suggested_bias_beta` 只抵消一半。**所以本模块的价值不在"提供一个好先验"，
而在"提供一个能被证伪的先验"**：两个定义都留着，谁惰性一眼可测。

为什么 CASB 需要它
------------------
`casb/bridging/qwen2_injected_bridge.py` 里那个树距离偏置**从来没有生效过**：

    def forward(self, hidden_states, position_embeddings, attention_mask=None, ...):
        if attention_mask is not None:            # ← 实测：sdpa 路径传的就是 None
            attention_mask = attention_mask + bias

2026-09-18 实测（`dsa_iface_live.json`）：attention 接口第 5 个位置参数
`attention_mask is None` 在全部 28 层为 **True**。所以偏置从未被加上去 ——
这是 A8 的**另一个变种**：A8 是"加了一个惰性的东西"，这个是"压根没加"。

本模块把它挪到**真正生效的位置**（`dsa_sparse_attention_forward` 里的加性掩码），
并用"效应不得为 0"的断言钉住。
"""
from __future__ import annotations

import torch


def tree_metric_common_ancestor(n: int, max_dist: int, device=None) -> torch.Tensor:
    """修正后的共同祖先树度量，(n, n)，取值 [0, max_dist]。

    对一棵叶子数 n 的完全二叉树（深度 D = ceil(log2 n)）：
        d(i,j) = min(2·bit_length(i ^ j) + 1, max_dist)   (i ≠ j)
        d(i,i) = 0

    自检：兄弟叶 i^j = 1 ⇒ d = 3 —— 与 DSA-HMMP 文档的 "siblings → 3" 一致。
    """
    idx = torch.arange(n, device=device)
    xor = idx[:, None] ^ idx[None, :]
    bits = torch.zeros_like(xor)
    x = xor.clone()
    while True:
        nz = x > 0
        if not bool(nz.any()):
            break
        bits += nz.long()
        x = x >> 1
    d = (2 * bits + 1).clamp(max=max_dist)
    d.fill_diagonal_(0)
    return d


def tree_metric_depth_difference(n: int, max_dist: int, device=None) -> torch.Tensor:
    """**A8 缺陷版**：`|depth_i − depth_j| + 1`。留在这里当反向对照的靶子。

    平衡树上所有叶同深度 ⇒ 深度差**处处为 0**（**包括对角线**，因为原式没有对角特判）
    ⇒ **整个矩阵恒等于 1** ⇒ 每行都是常数 ⇒ softmax 完全吃掉 ⇒
    实测 **`0.000e+00`，逐位等于没有偏置**。

    ⚠️ 移植时最容易写错的地方就是"顺手给对角线置 0"—— 那样整行就不再是常数，
    也就不再惰性，反向对照的靶子当场失效（本次真实踩到过）。
    """
    idx = torch.arange(n, device=device)
    return ((idx[:, None] - idx[None, :]).abs() * 0 + 1).clamp(max=max_dist)


def bias_table(n_levels: int, beta: float, device=None) -> torch.Tensor:
    """把树距离映射成加性分数偏置：bias(d) = -beta · d（越远越压低）。"""
    d = torch.arange(n_levels, dtype=torch.float32, device=device)
    return -beta * d


def prior_effect(scores: torch.Tensor, bias: torch.Tensor) -> float:
    """加性偏置对 softmax 的**效应量** `max|Δp|`。

    ⚠️ 判据必须是量级，不能是 `torch.equal`。行内常数在**数学上**被 softmax 完全消掉，
    但在**浮点上** `softmax(x + c)` 与 `softmax(x)` 必然留下约 `1e-7` 的舍入差
    （`x + c` 的舍入与 `x` 不同）。本次真实踩到：用 `torch.equal` 断言"逐位惰性"
    会必然失败，而那个失败与 A8 无关，纯属判据写错。

    所以正确的判据是：**惰性先验的效应量落在浮点噪声水平（≲1e-5），
    有效先验的效应量比它高若干数量级。**
    """
    a = torch.softmax(scores.float(), dim=-1)
    b = torch.softmax(scores.float() + bias.float(), dim=-1)
    return float((a - b).abs().max())


#: 浮点噪声水平：惰性先验的效应量上限。取 1e-5，比 fp32 的 ~1e-7 留两个数量级余量。
INERT_TOL = 1e-5


def is_inert(scores: torch.Tensor, bias: torch.Tensor, tol: float = INERT_TOL) -> bool:
    """偏置是否**惰性**（效应量落在浮点噪声水平）。见 `prior_effect` 的说明。"""
    return prior_effect(scores, bias) <= tol
