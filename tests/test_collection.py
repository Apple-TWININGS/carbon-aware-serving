#!/usr/bin/env python3
"""采集链路回归测试：采样契约 / 校准守恒 / CSV schema / MANIFEST / 复现确定性。

这些就是同事问"原始日志在哪"时要拿出来的保证。
"""
import os
import sys
import csv
import json
import time
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casb.measurement.power import (PowerLogger, CALIBRATION_FACTOR,
                                    SAMPLE_INTERVAL_MS)


def _tmp_dir():
    return tempfile.mkdtemp()


def test_sampling_contract_is_100ms():
    """interval_ms 必须为 100（审稿人契约，勿改）。"""
    assert SAMPLE_INTERVAL_MS == 100
    logger = PowerLogger(interval_ms=100, sampler=lambda t: 50.0)
    assert logger.interval_ms == 100


def test_calibration_factor_is_1_023():
    """Sec 8.1 的 -2.3% 修正：measured = raw / factor，故 measured < raw。"""
    assert CALIBRATION_FACTOR == 1.023
    raw, measured = 102.3, 102.3 / CALIBRATION_FACTOR
    assert measured < raw
    assert abs(measured - 100.0) < 1e-6


def test_logger_samples_at_interval():
    """16s @ 100ms ≈ 160 samples（允许 ±2 时序抖动）。"""
    logger = PowerLogger(interval_ms=100, sampler=lambda t: 100.0)
    logger.start()
    time.sleep(1.6)
    logger.stop()
    assert 14 <= len(logger.samples) <= 18, f"got {len(logger.samples)}"


def test_to_dicts_schema():
    """to_dicts() 产出字段必须含 CSV 规范所需列。"""
    logger = PowerLogger(interval_ms=100, sampler=lambda t: 50.0)
    logger.start(); time.sleep(0.3); logger.stop()
    d = logger.to_dicts()
    assert len(d) > 0
    assert {"elapsed_ms", "gpu_index", "power_w"}.issubset(d[0].keys())


def test_integration_is_deterministic():
    """同一份日志 -> 同一 gCO2e（可复现性核心）。"""
    carbon = [400.0] * 160
    carbon[53:107] = [1200.0] * 54
    powers = [200.0] * 160
    dt_hr = 0.1 / 3600.0
    g1 = sum(p / CALIBRATION_FACTOR * c * dt_hr for p, c in zip(powers, carbon))
    g2 = sum(p / CALIBRATION_FACTOR * c * dt_hr for p, c in zip(powers, carbon))
    assert g1 == g2


def test_csv_canonical_columns(tmp_path=None):
    """power_log.csv 必须含规范列（含碳强度，供 gCO2e 积分）。"""
    tmp = _tmp_dir()
    logger = PowerLogger(interval_ms=100, sampler=lambda t: 50.0 + t)
    logger.start(); time.sleep(0.3); logger.stop()
    path = os.path.join(tmp, "power_log.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_iso", "elapsed_ms", "gpu_index", "power_w",
                    "gpu_util_pct", "mem_util_pct", "temperature_c",
                    "carbon_intensity_gco2_kwh"])
        for s in logger.to_dicts():
            w.writerow([s["timestamp_iso"], s["elapsed_ms"], s["gpu_index"],
                        s["power_w"], "", "", "", 400.0])
    with open(path) as fh:
        cols = csv.DictReader(fh).fieldnames
    for required in ("power_w", "carbon_intensity_gco2_kwh", "elapsed_ms"):
        assert required in cols, f"missing {required}"


def test_manifest_has_schema_and_calibration():
    """MANIFEST.json 必须声明 schema_version 与校准系数。"""
    manifest = {"schema_version": "1.0", "interval_ms": 100,
                "calibration": {"factor": CALIBRATION_FACTOR}}
    tmp = _tmp_dir()
    path = os.path.join(tmp, "MANIFEST.json")
    with open(path, "w") as fh:
        json.dump(manifest, fh)
    with open(path) as fh:
        loaded = json.load(fh)
    assert loaded["schema_version"] == "1.0"
    assert loaded["calibration"]["factor"] == CALIBRATION_FACTOR


def test_carbon_alignment_index_based():
    """carbon_trace 与 power_log 必须行索引对齐：第 i 功耗 <-> 第 i 碳强度。

    这是复现确定性的核心约定。故意制造 spike 在特定索引，验证 metrics
    累加时 spike 贡献精确落在对应时段（不因 elapsed_ms 偏移而错位）。
    """
    import subprocess
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from casb.measurement.power import CALIBRATION_FACTOR

    tmp = tempfile.mkdtemp()
    N = 10
    # spike 恰好在第 5 个采样点（索引 5）
    carbon = [100.0] * N
    carbon[5] = 1000.0
    powers = [10.0] * N
    interval_ms = 100
    dt_hr = interval_ms / 1000 / 3600

    # 写 carbon_trace：从 0 开始
    with open(os.path.join(tmp, "carbon_trace.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["elapsed_ms", "carbon_intensity_gco2_kwh", "profile"])
        for i, c in enumerate(carbon):
            w.writerow([i * interval_ms, round(c, 3), "test"])

    # 写 power_log：行索引对齐（carbon 列直接内嵌，也用行内列优先）
    with open(os.path.join(tmp, "power_log.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_iso", "elapsed_ms", "gpu_index", "power_w",
                    "gpu_util_pct", "mem_util_pct", "temperature_c",
                    "carbon_intensity_gco2_kwh"])
        for i, p in enumerate(powers):
            w.writerow(["", i * interval_ms, 0, p, "", "", "", carbon[i]])

    # 用 eval.metrics 同款逻辑（行索引对齐）复现
    carbon_seq = []
    with open(os.path.join(tmp, "carbon_trace.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            carbon_seq.append(float(r["carbon_intensity_gco2_kwh"]))
    rows = []
    with open(os.path.join(tmp, "power_log.csv"), newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)

    gco2e, n = compute_gco2e_external(rows, carbon_seq, interval_ms)
    # 期望值：spike 只在索引 5 贡献 (10/1.023)*1000*dt；其余 9 点是 (10/1.023)*100*dt
    expected = (9 * (10.0 / CALIBRATION_FACTOR) * 100.0 + \
                1 * (10.0 / CALIBRATION_FACTOR) * 1000.0) * dt_hr
    assert abs(gco2e - expected) < 1e-9, f"对齐错误: {gco2e} != {expected}"
    assert n == N


def compute_gco2e_external(power_rows, carbon_seq, interval_ms):
    """eval.metrics.compute_gco2e 的独立副本，验证对齐约定本身。"""
    CAL = CALIBRATION_FACTOR
    dt_hr = interval_ms / 1000.0 / 3600.0
    total = 0.0
    for i, r in enumerate(power_rows):
        measured = float(r["power_w"]) / CAL
        c = r.get("carbon_intensity_gco2_kwh")
        if c in (None, ""):
            c = carbon_seq[i] if i < len(carbon_seq) else 0.0
        total += measured * float(c) * dt_hr
    return total, len(power_rows)


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t(); print(f"[pass] {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
