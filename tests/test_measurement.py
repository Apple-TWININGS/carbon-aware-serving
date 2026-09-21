"""能耗计量：校准除法 + gCO2e 换算 + 「读数缺失不得伪装成 0」的三态语义。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest
from casb.measurement.power import PowerLogger, CALIB_CORRECTION, PUE, carbon_per_token
from casb.measurement import power as power_mod
from casb.measurement.power import (
    PowerSample, PowerReadError, STATUS_OK, STATUS_NO_GPU, STATUS_READ_FAILED,
)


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


# ---------------------------------------------------------------------------
# 三态语义（ok / no_gpu / read_failed）
#
# 为什么这几条值得单独立测试: 本模块最容易出的错不是算错, 而是**把读不到当成 0 瓦**。
# 0 瓦会一路积分成 0 焦耳、再乘碳强度变成 0 碳排 —— 在报告里看起来像"完美零碳结果",
# 而它其实只说明**这次没读到**。下面把三种物理情形分别钉住。
# ---------------------------------------------------------------------------

def _tick_with(monkeypatch, behavior):
    """让 power 模块里的 nvidia-smi 按 behavior 表现, 然后手动 tick 一次。

    behavior(each_call_index) -> str 返回值 或 抛出的异常实例
    """
    state = {"n": 0}

    def fake_check_output(*a, **k):
        i = state["n"]
        state["n"] += 1
        r = behavior(i)
        if isinstance(r, BaseException):
            raise r
        return r

    monkeypatch.setattr(power_mod.subprocess, "check_output", fake_check_output)
    log = PowerLogger()
    return log, log.tick()


def test_no_gpu_binary_absent_is_a_distinguishable_degrade(monkeypatch):
    """nvidia-smi 不存在 = 环境降级(CI/沙盒), 允许 0 焦耳 —— 但状态必须标出来。"""
    log, s = _tick_with(monkeypatch, lambda i: FileNotFoundError("nvidia-smi"))
    assert s.status == STATUS_NO_GPU
    assert s.watts == 0.0
    log.samples = [PowerSample(0.0, 0.0, status=STATUS_NO_GPU),
                   PowerSample(1.0, 0.0, status=STATUS_NO_GPU)]
    assert log.total_joules() == 0.0, "无 GPU 环境仍按老行为返回 0（CI 兼容）"


def test_read_failure_refuses_to_report_zero_carbon(monkeypatch):
    """读取失败必须拒绝给结论 —— 不许把「没读到」算成「零碳」。"""
    import subprocess as sp
    log, s = _tick_with(monkeypatch, lambda i: sp.CalledProcessError(
        1, "nvidia-smi", output="No devices were found"))
    assert s.status == STATUS_READ_FAILED
    log.samples = [PowerSample(0.0, 0.0, status=STATUS_READ_FAILED),
                   PowerSample(1.0, 0.0, status=STATUS_READ_FAILED)]
    with pytest.raises(PowerReadError) as ei:
        log.total_joules()
    assert "No devices" in str(ei.value) or "read_failed" in str(ei.value), \
        "报错必须带上失败原因, 否则无法排查"
    with pytest.raises(PowerReadError):
        log.gco2e(400.0), "gco2e 也必须一并拒绝, 不能绕过"


def test_transient_failure_does_not_latch_the_no_gpu_degrade(monkeypatch):
    """⭐ 回归：一次偶发失败不许把 logger 永久打成「无 GPU」。

    早先的实现把 CalledProcessError 也判成 no_gpu 并**锁存**，
    于是运行途中一次瞬时读取失败，会让此后每一次 total_joules() 都静默返回 0.0
    —— 正是本模块最想根除的假零碳，只是换了个触发条件。
    """
    import subprocess as sp

    def behavior(i):
        return sp.CalledProcessError(1, "nvidia-smi") if i == 0 else "123.4\n"

    log, first = _tick_with(monkeypatch, behavior)
    assert first.status == STATUS_READ_FAILED
    second = log.tick()
    assert second.status == STATUS_OK, "第二次成功读取必须被当成成功, 不能沿用降级"
    assert second.watts == pytest.approx(123.4)


def test_parse_failure_is_read_failed(monkeypatch):
    """命令行没失败但输出不可解析（例如 N/A）也算读取失败。"""
    log, s = _tick_with(monkeypatch, lambda i: "N/A\n")
    assert s.status == STATUS_READ_FAILED


def test_manual_tick_works_without_start(monkeypatch):
    """docstring 说 tick() 支持手动调用 —— 就不该要求先 start()。"""
    log, s = _tick_with(monkeypatch, lambda i: "88.0\n")
    assert s.watts == pytest.approx(88.0) and s.status == STATUS_OK
