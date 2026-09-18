"""二次验证：把一个**逐位惰性**的树距离先验抓出来（DSA-HMMP 缺陷 A8 的跨库复现）。

存在理由
--------
邻库 DSA-HMMP 的自查发现：它的 `distance()` 返回的是**深度之差**。在平衡树上所有叶
同深度 ⇒ 非对角元恒为 1 ⇒ **整行是常数** ⇒ softmax 对行内常数完全不变 ⇒ 实测
**`0.000e+00`，逐位等于"没有偏置"**，而该库**209 个测试在两种定义下全部通过**。

这件事的教训不是"某个库写错了"，而是：**"加了一个先验"与"先验真的起了作用"
是两件事，而只有后者能被测出来**。所以本守卫的形态是 **效应量断言 + 反向对照**，
不是"函数返回值对不对"。

本文件同时守 CASB 自己一个同型缺陷
----------------------------------
`casb/bridging/qwen2_injected_bridge.py` 只在 `attention_mask is not None` 时加偏置，
而 2026-09-18 实测（`dsa_iface_live.json`）显示 sdpa 路径传的正是 `None` ⇒
**偏置从未生效**。A8 是"加了惰性的东西"，这个是"压根没加"，同一个病的两个变种。
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from casb.bridging.tree_distance import (
    INERT_TOL,
    bias_table,
    is_inert,
    prior_effect,
    tree_metric_common_ancestor,
    tree_metric_depth_difference,
)

N = 64
MAX_DIST = 16
BETA = 0.05


def test_siblings_get_the_documented_distance_of_three() -> None:
    """自检：兄弟叶（i^j == 1）在共同祖先度量下必须得 **3**。

    这条数与 DSA-HMMP 文档里写的 "siblings → 3" 对齐。对不上就说明移植时
    把定义抄错了 —— 而抄错一个先验的定义，比不写这个先验更糟。
    """
    d = tree_metric_common_ancestor(N, MAX_DIST)
    assert int(d[0, 1]) == 3, f"兄弟叶应为 3，实际 {int(d[0, 1])}"
    assert int(d[2, 3]) == 3
    assert int(d[0, 0]) == 0, "对角必须是 0"


def test_depth_difference_metric_is_constant_everywhere() -> None:
    """A8 的**指纹**：整个矩阵恒为 1（**含对角线**）。

    对角线也是 1 才是惰性的原因：原式 `|depth_i − depth_j| + 1` 没有对角特判，
    深度差处处为 0 ⇒ 全矩阵恒 1 ⇒ 每行常数 ⇒ softmax 吃掉。
    """
    d = tree_metric_depth_difference(N, MAX_DIST).numpy()
    assert set(d.flatten().tolist()) == {1.0}, (
        f"缺陷版应全矩阵恒为 1，实际取值集合 {sorted(set(d.flatten().tolist()))}")


def test_depth_difference_prior_is_inert_at_float_noise_level() -> None:
    """**核心断言**：缺陷版先验的效应量必须落在浮点噪声水平（A8 的可测形态）。

    ⚠️ 不用 `torch.equal`：行内常数在数学上被 softmax 完全消掉，但浮点上
    `softmax(x + c)` 与 `softmax(x)` 必然差 ~1e-7。判据是量级。
    """
    torch.manual_seed(0)
    scores = torch.randn(N, N) * 3.0
    d = tree_metric_depth_difference(N, MAX_DIST)
    bias = bias_table(MAX_DIST + 1, BETA)[d]
    eff = prior_effect(scores, bias)
    assert eff <= INERT_TOL, (
        f"缺陷版先验的效应量 {eff:.3e} 超过浮点噪声上限 {INERT_TOL:.0e} —— "
        f"反向对照的靶子失效（很可能是给对角线置 0 了，那样整行就不再是常数）")


def test_the_two_definitions_differ_by_orders_of_magnitude() -> None:
    """两个定义的效应量必须**差若干数量级** —— 这才是"惰性 vs 有效"的真判据。"""
    torch.manual_seed(0)
    scores = torch.randn(N, N) * 3.0
    eff_bad = prior_effect(scores, bias_table(MAX_DIST + 1, BETA)[
        tree_metric_depth_difference(N, MAX_DIST)])
    eff_ok = prior_effect(scores, bias_table(MAX_DIST + 1, BETA)[
        tree_metric_common_ancestor(N, MAX_DIST)])
    assert eff_ok > eff_bad * 100, (
        f"有效/惰性 的效应量只差 {eff_ok / max(eff_bad, 1e-12):.1f}× —— "
        f"不足两个数量级（惰性 {eff_bad:.3e} / 有效 {eff_ok:.3e}）")


def test_common_ancestor_prior_is_not_inert() -> None:
    """修正版必须**真的改变** softmax 输出 —— 否则等于又写了一个 A8。"""
    torch.manual_seed(0)
    scores = torch.randn(N, N) * 3.0
    d = tree_metric_common_ancestor(N, MAX_DIST)
    bias = bias_table(MAX_DIST + 1, BETA)[d]
    assert not is_inert(scores, bias), (
        "修正版先验没有产生任何效果 —— 这就是 A8 本身，不许合入")

    a = torch.softmax(scores.float(), dim=-1)
    b = torch.softmax(scores.float() + bias.float(), dim=-1)
    effect = float((a - b).abs().max())
    assert effect > 1e-3, f"效应量过小（max|Δp| = {effect:.3e}），不足以称'生效'"


def test_effect_is_nonzero_at_every_n_tested() -> None:
    """修正版在若干 N 上都必须**非惰性**——防止"只在某个长度下有效"的假先验。

    不主张效应随 N 单调（那是 DSA-HMMP 在**它自己的**得分分布上的观测，
    本模块的随机得分不必然复现）。这里只钉住真正承重的那条：**处处非惰性**。
    """
    torch.manual_seed(0)
    for n in (32, 64, 128, 512):
        scores = torch.randn(n, n) * 3.0
        d = tree_metric_common_ancestor(n, MAX_DIST)
        bias = bias_table(MAX_DIST + 1, BETA)[d]
        assert not is_inert(scores, bias), f"N={n} 时修正版先验惰性了"


def test_inertness_detector_is_not_a_tautology() -> None:
    """反向对照：惰性检测器必须**能报出效果**，不能恒返回 True。

    否则 `test_depth_difference_prior_is_bit_exactly_inert` 通过只是因为
    检测器永远返回 True（假守卫）。
    """
    torch.manual_seed(0)
    scores = torch.randn(N, N) * 3.0
    nonconstant = torch.randn(N, N)          # 逐元素随机的加性偏置 ⇒ 必然有影响
    assert not is_inert(scores, nonconstant), (
        "惰性检测器对逐元素随机偏置仍报 True —— 它是假守卫")


@pytest.mark.parametrize("beta", [0.0, 0.05])
def test_zero_beta_is_the_control(beta: float) -> None:
    """`beta = 0` 是天然控制组：偏置恒为 0 ⇒ 必须逐位惰性。"""
    torch.manual_seed(0)
    scores = torch.randn(N, N) * 3.0
    d = tree_metric_common_ancestor(N, MAX_DIST)
    bias = bias_table(MAX_DIST + 1, beta)[d]
    if beta == 0.0:
        assert is_inert(scores, bias), "beta=0 时偏置恒为 0，必须逐位惰性"
    else:
        assert not is_inert(scores, bias), "beta>0 时必须产生效果"
