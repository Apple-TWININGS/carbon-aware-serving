"""策略单测：guardrail 强制 FULL、漂移预算、EMA。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from casb.policy import CarbonAwarePolicy, PolicyConfig, Decision
from casb.guardrail import Guardrail, Request, TTFT_LIMIT_MS


def test_force_full_on_interactive():
    p = CarbonAwarePolicy(PolicyConfig(drift_init=0.5))
    g = Guardrail(p)
    d = g.decide(Request("interactive"), carbon_intensity=500.0)
    assert d.mode == "full" and d.forced_by == "guardrail"


def test_high_carbon_bridges():
    p = CarbonAwarePolicy(PolicyConfig(drift_init=0.5, th_high=400))
    d = p.update(800.0)          # 远高于 th_high
    assert d.mode == "bridge"


def test_low_carbon_full():
    p = CarbonAwarePolicy(PolicyConfig(drift_init=0.5))
    d = p.update(50.0)           # 远低于 th_low
    assert d.mode == "full"


def test_drift_budget_eventually_forces_full():
    cfg = PolicyConfig(drift_init=0.5, drift_decay=0.3, th_high=400)
    p = CarbonAwarePolicy(cfg)
    # 连续 bridge 耗尽预算
    p.update(800.0); p.update(800.0); p.update(800.0)
    assert p.drift_budget < cfg.drift_decay
    d = p.update(800.0)
    assert d.mode == "full" and d.forced_by == "drift_budget"


def test_ema_smoothing():
    p = CarbonAwarePolicy(PolicyConfig(ema_alpha=0.3))
    p.update(100.0); p.update(900.0)
    # EMA 应在 100 与 900 之间
    assert 100 < p.ema < 900
