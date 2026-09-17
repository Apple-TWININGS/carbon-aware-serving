"""守卫 fig.3 的注释：**图里写的话必须由图里的点算出来**。

存在理由
--------
fig.3 曾在棕线上写着「低负载下服务自然只凑到 batch≈1 / 实测散点在这里跨过 50%」，
指向 λ*_B1 = 28.5 tok/s。但散点（每点用自己的 Δe）实际是在 **λ≈34** 处跨过 50%：

    (16, 33.0%) → (64, 64.6%)  ⇒  按 log λ 插值，50% 落在 λ≈34

两者差 1.2 倍。这不是量级错误，但它是**同一类错误的又一次**：
本仓库反复栽在「文档/图上的数字与产物对不上」，只不过这次漂在一张 PNG 上。
所以修法不是把 28.5 改成 34，而是**让那个数由散点自己算出来**
（`sigma_curve.scatter_crossing`），并在这里守住三件事：

1. 插值函数本身算得对（合成数据反向对照）；
2. 它在真产物上给出的跨点确实落在两个相邻散点之间（证明它真的在用那些点）；
3. `_labels()` 里**不再写死**那个数——否则下一个人手改标签就能让守卫失效。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import sigma_curve as SC  # noqa: E402

ARTIFACT = ROOT / "data/results/load_regime_a800.json"


def _load_rows() -> list[dict]:
    if not ARTIFACT.is_file():
        pytest.skip("load_regime_a800.json 不在本机")
    doc = SC.load_artifact(ARTIFACT)
    return SC.rows_by_kind(doc, "load")


def test_scatter_crossing_interpolates_in_log_lambda() -> None:
    """合成数据反向对照：跨点必须按 log λ 插值，不是算术插值。

    取 (10, 0.0) → (1000, 1.0)：50% 在 log 上正好是中点，即 λ=100。
    若实现写成算术插值会得到 505，一眼可辨。
    """
    rows = [{"kind": "load", "lam_target": 10.0, "optimizable_share_realized": 0.0},
            {"kind": "load", "lam_target": 1000.0, "optimizable_share_realized": 1.0}]
    got = SC.scatter_crossing(rows, 0.5)
    assert got is not None
    assert abs(got - 100.0) < 0.5, f"log 插值的中点应是 λ=100，算得 {got:.2f}"


def test_scatter_crossing_returns_none_when_it_never_crosses() -> None:
    """没跨过就返回 None——**不许编一个数出来**（图注会退回不带数字的说法）。"""
    rows = [{"kind": "load", "lam_target": 10.0, "optimizable_share_realized": 0.1},
            {"kind": "load", "lam_target": 100.0, "optimizable_share_realized": 0.2}]
    assert SC.scatter_crossing(rows, 0.5) is None


def test_crossing_on_the_real_artifact_sits_between_two_plotted_points() -> None:
    """真产物上：跨点必须落在两个相邻散点之间——证明它用的是画出来的那些点。"""
    rows = _load_rows()
    cross = SC.scatter_crossing(rows, 0.5)
    assert cross is not None and cross == cross, "E1 的散点应当跨过 50%"
    lams = sorted(float(r["lam_target"]) for r in rows)
    assert any(a < cross < b for a, b in zip(lams, lams[1:])), \
        f"跨点 λ≈{cross:.1f} 不在任何相邻散点之间：散点是 {lams}"


def test_crossing_differs_from_lambda_star_b1() -> None:
    """跨点与 λ*_B1 **不是同一个数**——这正是当初把图注写错的原因，必须留在档案里。

    若哪天两者真的相等（比如换了产物），这条会红：那时才适合把图上那句话合并。
    在此之前，图注只能引用散点自己插值出来的那个数。
    """
    rows = _load_rows()
    cross = SC.scatter_crossing(rows, 0.5)
    lam_star_b1 = SC.canonical_reference()["lam_star_b1_tok_s"]
    ratio = max(cross, lam_star_b1) / min(cross, lam_star_b1)
    assert ratio > 1.05, (
        f"散点跨 50% 的 λ（{cross:.1f}）与 λ*_B1（{lam_star_b1:.1f}）几乎相同；"
        f"若确实如此，请重新审视 fig.3 的图注该引用哪一个")


def test_figure_labels_do_not_hardcode_the_crossing() -> None:
    """图标签里**不许写死**跨点数值（旧版写死了 28.5，于是图说了一句它没画出来的话）。"""
    for zh in (True, False):
        for key, text in SC._labels(zh).items():
            assert "28.5" not in text, (
                f"标签 {key!r} 里写死了 λ*_B1 的数值；跨点必须由 scatter_crossing 算出来")
            assert "34" not in text, (
                f"标签 {key!r} 里写死了跨点数值；它必须由 scatter_crossing 算出来")
