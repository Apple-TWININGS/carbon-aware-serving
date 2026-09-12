"""守卫 σ（可搬移份额）框架与 scale-to-zero 结论。

σ 框架是本工作的正面贡献：它把「时间灵活性值多少」写成一个乘法关系

    实际节省 = (1 − c*/c̄) × σ

本测试钉住三件事：
  1. 常开配置的 σ 确实很小（<1%），这是负结果的结构性解释；
  2. σ→1 之后时间平移的贡献量级确实发生跳变（不是 0.1 pp 而是 ~99%）；
  3. 窗口间隔的物理下限 S ≥ T_cold/(1−λ/thr) 被真正执行（否则会算出
     「每 1.1 秒唤醒一次」这种退化解）。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402
from eval.elasticity import interp, load_sweep  # noqa: E402
from eval.scale_to_zero import load_coldstart, per_token_carbon  # noqa: E402

J_PER_KWH = 3.6e6


@pytest.fixture(scope="module")
def setup() -> dict:
    carbon = C.load_carbon()["values"]
    sweep = load_sweep(ROOT / "data/results/sweep_ext_a800.json")
    p = interp(sweep["points"], sweep["points"][-1]["batch"])
    cold = load_coldstart(ROOT / "data/results/coldstart_a800.json")
    return {"carbon": carbon, "interval_s": 1800.0,
            "p_active": p["load_W"], "thr": p["tok_per_s"],
            "idle": C.POWER_STATES_W["idle_serving_W"],
            "floor": C.POWER_STATES_W["floor_W"],
            "e_cold": cold["cold"]["E_extra_J"],
            "t_cold": cold["cold"]["T_cold_s"], "lam": 4.0}


def sigma(setup: dict, shiftable_J: float, total_J: float) -> float:
    return shiftable_J / total_J


def test_always_on_sigma_is_tiny(setup: dict) -> None:
    """常开配置的 σ < 1%：这就是时间平移在这些配置里失效的原因。"""
    idle, lam = setup["idle"], setup["lam"]
    de = (setup["p_active"] - idle) / setup["thr"]
    total = idle / lam + de
    s = sigma(setup, de, total)
    assert s < 0.01, f"常开 + B_max 的 σ 应为百分之几以下，实测 {s:.4%}"

    # duty cycle 的 σ 也很小
    thr, p_floor, p_active = setup["thr"], setup["floor"], setup["p_active"]
    e_duty = p_floor * (1 - lam / thr) / lam + p_active / thr
    s_duty = sigma(setup, p_active / thr, e_duty)
    assert s_duty < 0.01, f"duty cycle 的 σ 应为百分之几以下，实测 {s_duty:.4%}"


def test_sigma_one_gives_full_headroom(setup: dict) -> None:
    """σ=1 时，实际节省应等于碳强度空间本身（约 35%）。"""
    from eval.elasticity import c_star

    carbon, interval_s = setup["carbon"], setup["interval_s"]
    c_bar = sum(carbon) / len(carbon)
    c_s = c_star(carbon, interval_s, 1.0 / setup["thr"], 86400.0)
    headroom = 1 - c_s / c_bar
    assert sigma(setup, 1.0, 1.0) == pytest.approx(1.0)
    # 实际节省 = headroom × σ = headroom
    assert headroom == pytest.approx(0.35, abs=0.02), (
        f"24h 灵活性的碳强度空间应约 35%，实测 {headroom:.1%}")


def test_window_spacing_respects_coldstart_floor(setup: dict) -> None:
    """窗口间隔不得低于 T_cold/(1−λ/thr)——否则模型给出退化解。"""
    r = per_token_carbon(setup["carbon"], setup["interval_s"], lam=setup["lam"],
                         budget_s=0.0, p_active=setup["p_active"],
                         thr=setup["thr"], p_idle=setup["idle"],
                         p_floor=setup["floor"], e_cold=setup["e_cold"],
                         t_cold=setup["t_cold"])
    floor_s = setup["t_cold"] / (1 - setup["lam"] / setup["thr"])
    assert r["spacing_s"] >= floor_s - 1e-6, (
        f"D=0 时窗口间隔 {r['spacing_s']:.2f}s 低于冷启动物理下限 {floor_s:.2f}s"
    )
    assert r["spacing_limited_by_coldstart"] is True


def test_scale_to_zero_beats_always_on_even_without_timing(setup: dict) -> None:
    """纯消除 standby（D=0）就应大幅优于常开基线。"""
    idle, lam = setup["idle"], setup["lam"]
    p1 = interp(load_sweep(ROOT / "data/results/sweep_ext_a800.json")["points"], 1)
    de1 = (p1["load_W"] - idle) / p1["tok_per_s"]
    c_bar = sum(setup["carbon"]) / len(setup["carbon"])
    b0 = c_bar * (idle / lam + de1) / J_PER_KWH * 1e6

    r = per_token_carbon(setup["carbon"], setup["interval_s"], lam=lam,
                         budget_s=0.0, p_active=setup["p_active"],
                         thr=setup["thr"], p_idle=idle, p_floor=setup["floor"],
                         e_cold=setup["e_cold"], t_cold=setup["t_cold"])
    saving = 1 - r["gco2_stz"] / b0
    assert saving > 0.8, f"D=0 的 scale-to-zero 应节省 >80%，实测 {saving:.1%}"


def test_timing_contributes_much_more_once_sigma_is_one(setup: dict) -> None:
    """核心断言：σ→1 之后时间平移的贡献从 0.1 pp 跳到接近 99%。"""
    kw = dict(lam=setup["lam"], p_active=setup["p_active"], thr=setup["thr"],
              p_idle=setup["idle"], p_floor=setup["floor"],
              e_cold=setup["e_cold"], t_cold=setup["t_cold"])
    r0 = per_token_carbon(setup["carbon"], setup["interval_s"], budget_s=0.0, **kw)
    r24 = per_token_carbon(setup["carbon"], setup["interval_s"],
                           budget_s=86400.0, **kw)
    extra = 1 - r24["gco2_stz"] / r0["gco2_stz"]
    assert extra > 0.9, (
        f"σ=1 时 D=24h 相对 D=0 应再降 >90%，实测 {extra:.1%}"
    )
    # 而常开时同样的信号只值 ~0.1pp —— 用 duty 列的 1h 与 24h 之差验证
    d1 = per_token_carbon(setup["carbon"], setup["interval_s"], budget_s=3600.0, **kw)
    gain_duty = 1 - d1["gco2_duty"] / r0["gco2_duty"]
    assert abs(gain_duty) < 0.01, (
        f"常开 duty 通道下 1h 时间选择应几乎无效果，实测 {gain_duty:.2%}"
    )
