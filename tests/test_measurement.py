"""能耗计量：校准除法 + gCO2e 换算。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from casb.measurement.power import PowerLogger, CALIB_CORRECTION, PUE, carbon_per_token


def test_calibration_divides_by_1023():
    # 手动构造恰好 2 个样本、间隔 1s，恒定 100W
    # 梯形积分: (100+100)/2 * 1s = 100J；校准后 = 100 / 1.023
    # 不走 start()（会启后台线程），直接填充 samples，完全确定。
    from casb.measurement.power import PowerSample
    log = PowerLogger(sampler=lambda t: 100.0)
    log.samples = [PowerSample(0.0, 100.0), PowerSample(1.0, 100.0)]
    assert abs(log.total_joules() - 100.0 / CALIB_CORRECTION) < 1e-6


def test_carbon_per_token():
    assert carbon_per_token(10.0, 100) == pytest.approx(0.1)


def test_zero_tokens_safe():
    # n_tokens=0 视为无产出，每 token 碳排定义为 0（不除零）
    assert carbon_per_token(5.0, 0) == 0.0
