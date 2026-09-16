"""pytest 入口：把 σ 的三条口径纪律**钉死**，使它们改不坏。

为什么需要这个测试文件
----------------------
本仓库曾经同时活着 **五个** 都叫「σ」的量，数值最多相差 50×：

    0.198%   λ=4，反事实 B=256 能效配置，服务态基线      ← 论文头条
    9.7%     λ=4，实测凑批 B≈1（吞吐 2.9 tok/s），服务态基线  ← E1 绿圈
    0.54%    λ=4，两策略对照**反解**（实际节省 ÷ 碳强度空间）
    76.7%    吞吐上限，服务态基线
    视点而定  各点自己的 Δe

它们在不同的表/图/README 段落里都只被写成「σ」。读者把 0.198% 与 9.7% 并排读，
会算出 24.0%×9.7%=2.3% 的节省，从而得出「本文结论错误」——**而两个数都对**。

`eval/sigma.py` 把三元组做成了**代码约束**。本文件守护那个约束不被绕过：
一旦有人图省事退回「算一个裸 σ」，这些测试会红。

⚠️ 这些测试**不需要 GPU、不需要产物**——只验证接口契约。
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.sigma import (  # noqa: E402
    BASE_FLOOR, BASE_PRECONTEXT, BASE_SERVING,
    CONFIG_B1, CONFIG_B256, CONFIG_NATURAL,
    CROSS_CONFIG_WARNING, SigmaTriplet, TripletIncomplete,
    baseline_power, delta_e_from_power, lam_star, lam_star_with_config,
    sigma, triplet,
)


# ---------------------------------------------------------------------------
# 纪律 1：三元组缺一不可
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("missing", ["config", "baseline", "lam_real", "delta_e"])
def test_missing_any_element_of_triplet_is_rejected(missing):
    """少任何一个元素都必须报错——**这是本模块存在的全部理由**。

    若这条测试红了，说明有人给参数加了默认值，于是「三元组」退化成可选注释，
    σ 又会变回一个没有口径的数。
    """
    kw = {"config": CONFIG_B256, "baseline": BASE_SERVING,
          "lam_real": 4.0, "delta_e": 0.0342}
    kw.pop(missing)
    with pytest.raises(TypeError):
        sigma(**kw)  # type: ignore[arg-type]


def test_positional_arguments_are_rejected():
    """三元组必须关键字传入：位置参数会让它被静默漏掉。"""
    with pytest.raises(TypeError):
        sigma(CONFIG_B256, BASE_SERVING, 4.0, 0.0342)  # type: ignore[misc]


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_non_positive_throughput_is_rejected(bad):
    with pytest.raises(TripletIncomplete):
        sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=bad, delta_e=0.0342)


def test_negative_delta_e_is_rejected():
    """Δe<0 意味负载功率低于基线 ⇒ 口径错了，不能算成一个负的 σ。"""
    with pytest.raises(TripletIncomplete):
        sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, delta_e=-0.01)


# ---------------------------------------------------------------------------
# 纪律 2：未登记的取值必须报错
# ---------------------------------------------------------------------------

def test_unregistered_config_is_rejected():
    """未登记的配置无法在产物里被区分开 ⇒ 等于把 σ 变回无口径的数。"""
    with pytest.raises(TripletIncomplete):
        sigma(config="B=999", baseline=BASE_SERVING, lam_real=4.0, delta_e=0.03)


def test_unregistered_baseline_is_rejected():
    with pytest.raises(TripletIncomplete):
        sigma(config=CONFIG_B256, baseline="whatever", lam_real=4.0, delta_e=0.03)


def test_error_message_tells_you_how_to_fix_it():
    """报错必须说清怎么办，而不只是「非法取值」。"""
    with pytest.raises(TripletIncomplete) as ei:
        sigma(config="B=999", baseline=BASE_SERVING, lam_real=4.0, delta_e=0.03)
    assert "登记" in str(ei.value)


# ---------------------------------------------------------------------------
# 纪律 3：σ 的数值必须与仓库头条一致（回归锚点）
# ---------------------------------------------------------------------------

def test_headline_sigma_reproduces_paper_number():
    """论文头条：σ<0.4%，指 (B=256, 服务态, λ=4)。

    这个数出现在 README 主结果、PAPER.md 与三份简历里。它一变，
    全仓库的口径叙述都要跟着改——所以钉在这里。
    """
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, delta_e=0.0342, source="test")
    assert isinstance(t, SigmaTriplet)
    assert 0.0015 < t.sigma < 0.0025, f"头条 σ 漂了：{t.sigma:.4%}"
    assert t.immovable_J_per_tok == pytest.approx(68.98 / 4.0, rel=1e-6)


def test_cross_config_spread_is_large_and_expected():
    """跨配置差约 50×——**这正是「σ 必须带三元组」的量化理由**。

    如果哪天这个比值塌到 1，说明两套口径被合并了；那时应当**主动**改本测试
    与 README，而不是让一个沉默的变化发生。
    """
    headline = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
                     lam_real=4.0, delta_e=0.0342)
    natural = sigma(config=CONFIG_NATURAL, baseline=BASE_SERVING,
                    lam_real=2.86, delta_e=2.59942)
    ratio = natural.sigma / headline.sigma
    assert 30 < ratio < 80, f"跨配置比值异常：{ratio:.1f}×"
    # 低配比高，是因为该点吞吐低 ⇒ Δe 被撑大。**这是机制，不只是事实。**
    assert natural.delta_e_J_per_tok > headline.delta_e_J_per_tok * 50


def test_same_lambda_different_config_are_not_comparable():
    """同 λ、不同配置的两个 σ 都必须能算出来，且**没有被合并成一个数**。"""
    a = sigma(config=CONFIG_B256, baseline=BASE_SERVING, lam_real=4.0, delta_e=0.0342)
    b = sigma(config=CONFIG_B1, baseline=BASE_SERVING, lam_real=4.0, delta_e=2.4161)
    assert a.sigma != b.sigma
    assert a.config != b.config
    # 口径标签必须能区分它们（引用时要带上）
    assert a.label() != b.label()


# ---------------------------------------------------------------------------
# 基线口径：两种都给，差约 2×
# ---------------------------------------------------------------------------

def test_serving_and_floor_baselines_differ_by_about_two():
    """服务态与硬地板基线差约 1.6–1.8×——两条都实测过，**都不能省**。

    本测试**从实测数据算**，不硬编码：取 `sweep_ext_a800.json` 的批扫描点，
    对每个 batch 档算两种基线下的 σ。实测比值：B=1 为 1.640、B=16 为 1.758、
    B=64 为 1.723、B=256 为 1.663（`eval/shiftability.py` 打印的同一组）。

    ⚠️ 留一条注记，因为这里犯过两次：地板口径多补进来的那一段
    `(P_idle−P_floor)` **按吞吐摊，不是按 λ 摊**；而且比值**不是常数 2×**——
    它随 `(P_idle−P_floor)/throughput` 与 Δe 的相对大小而变。
    「分母该用 λ 还是 throughput」正是这一轮口径混乱的同一类根源。
    """
    from eval.elasticity import interp, load_sweep
    sw = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    p_idle = baseline_power(BASE_SERVING)
    p_floor = baseline_power(BASE_FLOOR)

    ratios = {}
    for batch in (1, 16, 64, 256):
        pt = interp(sw["points"], batch)
        thr = pt["tok_per_s"]
        de = (pt["load_W"] - p_idle) / thr
        serving = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
                        lam_real=4.0, delta_e=de)
        floor = sigma(config=CONFIG_B256, baseline=BASE_FLOOR, lam_real=4.0,
                      delta_e=de + (p_idle - p_floor) / thr)
        assert floor.sigma > serving.sigma
        ratios[batch] = floor.sigma / serving.sigma

    assert all(1.5 < r < 1.9 for r in ratios.values()), \
        f"地板/服务态比值超出实测区间：{ {k: round(v, 3) for k, v in ratios.items()} }"
    # 比值随 batch 变化而不是常数 ⇒ 引用时必须写明是哪种口径
    assert len(set(round(r, 3) for r in ratios.values())) > 1


def test_baselines_all_resolvable():
    for b in (BASE_SERVING, BASE_FLOOR, BASE_PRECONTEXT):
        assert baseline_power(b) > 0


# ---------------------------------------------------------------------------
# λ* 依赖 B：这是最容易被引用错的一个量
# ---------------------------------------------------------------------------

def test_lambda_star_depends_on_batch_config():
    """λ*_{B=1}=28.5 vs λ*_{B=256}=2016.4，**相差 71×**。

    引用 λ* 而不写 B，等于引用一个没有定义的量。
    """
    b1 = lam_star_with_config(config=CONFIG_B1, baseline=BASE_SERVING,
                              delta_e=2.4161)
    b256 = lam_star_with_config(config=CONFIG_B256, baseline=BASE_SERVING,
                                delta_e=0.03421)
    assert b1["lam_star_tok_s"] == pytest.approx(28.5, abs=0.5)
    assert b256["lam_star_tok_s"] == pytest.approx(2016.4, abs=2.0)
    ratio = b256["lam_star_tok_s"] / b1["lam_star_tok_s"]
    assert 60 < ratio < 80, f"λ* 跨配置比值异常：{ratio:.1f}×"
    # 标签必须自带配置与基线
    assert "B=1" in b1["label"] and "B=256" in b256["label"]


def test_lambda_star_is_the_sigma_50pct_crossing():
    """λ* 的定义性质：在 λ* 处 σ 恰为 50%（同一三元组内）。"""
    de = 0.03421
    ls = lam_star(baseline_power(BASE_SERVING), de)
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING, lam_real=ls, delta_e=de)
    assert t.sigma == pytest.approx(0.5, abs=1e-9)


def test_lambda_star_rejects_zero_delta_e():
    with pytest.raises(TripletIncomplete):
        lam_star(68.98, 0.0)


# ---------------------------------------------------------------------------
# 饱和标记：饱和点上必须用 λ_real
# ---------------------------------------------------------------------------

def test_saturated_point_is_flagged():
    """λ_real 明显低于 λ_target ⇒ 标记饱和，提醒引用时用实测吞吐。"""
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=12.2, lam_target=16.0, delta_e=2.79)
    assert t.saturated is True
    assert "饱和" in t.label()


def test_unsaturated_point_is_not_flagged():
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=15.9, lam_target=16.0, delta_e=2.79)
    assert t.saturated is False


def test_no_target_means_no_saturation_claim():
    """没给 λ_target 就不许猜饱和——缺少信息时保持沉默，而不是默认 False 的断言。"""
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, delta_e=0.0342)
    assert t.saturated is False
    assert t.lam_target_tok_s is None


# ---------------------------------------------------------------------------
# Δe 的派生：基线与配置必须同口径
# ---------------------------------------------------------------------------

def test_delta_e_from_power_matches_manual():
    de = delta_e_from_power(p_active=208.9, p_baseline=190.2,
                            throughput_tok_s=753.6)
    assert de == pytest.approx((208.9 - 190.2) / 753.6, rel=1e-12)


def test_delta_e_rejects_zero_throughput():
    with pytest.raises(TripletIncomplete):
        delta_e_from_power(p_active=200.0, p_baseline=69.0, throughput_tok_s=0.0)


# ---------------------------------------------------------------------------
# 产物形状：三元组必须自描述
# ---------------------------------------------------------------------------

def test_as_row_carries_the_whole_triplet():
    """落盘的行必须自带口径——否则产物又被读成一个裸 σ。"""
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, lam_target=4.0, delta_e=0.0342, source="test")
    row = t.as_row()
    for key in ("config", "baseline", "lam_real_tok_s", "delta_e_J_per_tok",
                "p_baseline_W", "immovable_J_per_tok", "total_J_per_tok",
                "sigma", "sigma_pct", "idle_share", "source"):
        assert key in row, f"产物行缺字段 {key}"
    assert row["sigma_pct"] == pytest.approx(row["sigma"] * 100)
    assert row["idle_share"] == pytest.approx(1.0 - row["sigma"])


def test_as_row_is_json_serializable():
    import json
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, delta_e=0.0342)
    json.dumps(t.as_row())          # 不抛异常即可


def test_triplet_alias_returns_a_triplet():
    """`triplet()` 是 `sigma()` 的语义化别名——它必须返回三元组，不是一个 float。"""
    t = triplet(config=CONFIG_B256, baseline=BASE_SERVING,
                lam=4.0, delta_e=0.0342)
    assert isinstance(t, SigmaTriplet)


def test_str_is_self_describing():
    """打印一个 σ 必须顺带打印它的三元组——这是本模块的设计意图。"""
    t = sigma(config=CONFIG_B256, baseline=BASE_SERVING,
              lam_real=4.0, delta_e=0.0342)
    s = str(t)
    assert "B=256" in s and "服务态" in s and "λ_real=4.00" in s


# ---------------------------------------------------------------------------
# 引用规则文本必须与代码一致
# ---------------------------------------------------------------------------

def test_citation_rule_mentions_all_three_elements():
    for token in ("能效配置", "空闲基线", "实际吞吐"):
        assert token in CROSS_CONFIG_WARNING or token in _citation_text()


def _citation_text() -> str:
    from eval.sigma import CITATION_RULE
    return CITATION_RULE


def test_citation_rule_names_the_headline_config():
    """引用规则里必须写明「本仓库 σ<0.4% 指哪一档」——否则它无法被落地。"""
    t = _citation_text()
    assert "B=256" in t and "服务态" in t
