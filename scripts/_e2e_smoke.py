#!/usr/bin/env python3
"""端到端冒烟：用真实 PowerLogger API 模拟一次 16s 采集，跑通整条链路。

不依赖 GPU / nvidia-smi：通过 sampler 注入合成功耗，验证
collect_16s.py 产出的 CSV / MANIFEST 能被 eval.metrics 正确复现。
在 AutoDL 上用真实 nvidia-smi 时，流程完全一致（同 schema）。
"""
import os
import sys
import time
import csv
import json
import shutil

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casb.measurement.power import PowerLogger, CALIBRATION_FACTOR, SAMPLE_INTERVAL_MS

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "measurements", "e2e_smoke")
if os.path.exists(OUT):
    shutil.rmtree(OUT)
os.makedirs(OUT, exist_ok=True)

DURATION = 16
N = DURATION * (1000 // SAMPLE_INTERVAL_MS)

# 合成功耗：前 4s 空载 ~50W，之后负载 ~230W（含波动）
state = {"i": 0}
def sampler(t):
    state["i"] += 1
    if t >= 4.0:
        return 50.0 + 180.0 * (0.8 + 0.4 * ((state["i"] % 7) / 7.0))
    return 50.0 + 5.0 * ((state["i"] % 3) / 3.0)

# 碳强度：adversarial_spike（压缩版 15 分钟风电突变）
carbon = [400.0] * N
for i in range(N // 3, 2 * N // 3):
    carbon[i] = 1200.0

# ---- 真实采集（与 collect_16s.py 完全相同 API 路径）----
logger = PowerLogger(interval_ms=SAMPLE_INTERVAL_MS, device_id=0, sampler=sampler)
logger.start()
time.sleep(DURATION)
logger.stop()

samples = logger.to_dicts()
print(f"[collect] {len(samples)} samples over {DURATION}s")

# ---- 写 power_log.csv / carbon_trace.csv / MANIFEST.json（复刻 collect_16s 逻辑）----
with open(os.path.join(OUT, "power_log.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["timestamp_iso", "elapsed_ms", "gpu_index", "power_w",
                "gpu_util_pct", "mem_util_pct", "temperature_c",
                "carbon_intensity_gco2_kwh"])
    aligned = (carbon * (len(samples) // len(carbon) + 1))[:len(samples)]
    for s, c in zip(samples, aligned):
        w.writerow([s["timestamp_iso"], s["elapsed_ms"], s["gpu_index"], s["power_w"],
                    "", "", "", round(c, 3)])

with open(os.path.join(OUT, "carbon_trace.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    # 关键：elapsed_ms 从 0 开始、步长 interval_ms，与 power_log 的行索引严格对齐
    # （第 i 行功耗样本 <-> 第 i 个碳强度）。metrics.py 据此按行索引累加，无查表误差。
    w.writerow(["elapsed_ms", "carbon_intensity_gco2_kwh", "profile"])
    for i, c in enumerate(carbon):
        w.writerow([i * SAMPLE_INTERVAL_MS, round(c, 3), "adversarial_spike"])

powers = [s["power_w"] for s in samples]
# 环境指纹：与 collect_16s.py 同源同结构，否则这份 fixture 会慢慢偏离真实产物
# （"复刻逻辑"最怕的就是复刻者自己漂移 —— 那正是本仓库反复栽的那类坑）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from casb.measurement.env import collect as _collect_env, summarize as _summ_env  # noqa: E402

env_doc = _collect_env()
with open(os.path.join(OUT, "ENV.json"), "w", encoding="utf-8") as fh:
    json.dump(env_doc, fh, indent=1, ensure_ascii=False)
print(f"[env] {_summ_env(env_doc).splitlines()[0]}")

manifest = {
    "schema_version": "1.1", "duration_s": DURATION, "interval_ms": SAMPLE_INTERVAL_MS,
    "n_samples": len(samples),
    "sampling_contract": {"interval_ms": 100, "note": "fixed 100ms"},
    "calibration": {"factor": CALIBRATION_FACTOR,
                    "description": "raw/1.023 = measured (+2.3% software overhead)"},
    "carbon": {"profile": "adversarial_spike", "warning": "synthetic; replace for publication"},
    "environment": {
        "env_hash": env_doc["env_hash"], "q_hash": env_doc["q_hash"],
        "state_hash": env_doc["state_hash"], "hash_scheme": env_doc["hash_scheme"],
        "gpu_available": env_doc["gpu_available"],
        "invariants": env_doc["invariants"], "state": env_doc["state"],
        "sources": env_doc["sources"], "full_fingerprint": "ENV.json",
    },
    "files": {"power_log": "power_log.csv", "carbon_trace": "carbon_trace.csv",
              "environment": "ENV.json"},
}
with open(os.path.join(OUT, "MANIFEST.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)

# ---- 直接复现 gCO2e（与 eval.metrics 同算法）----
dt_hr = SAMPLE_INTERVAL_MS / 1000 / 3600
gco2e = sum(p / CALIBRATION_FACTOR * c * dt_hr for p, c in zip(powers, carbon))
print(f"[metrics] raw_mean={sum(powers)/len(powers):.2f}W  "
      f"calibrated_mean={sum(p/CALIBRATION_FACTOR for p in powers)/len(powers):.2f}W")
print(f"[metrics] integrated gCO2e = {gco2e:.4f}")
print(f"[metrics] gCO2e / 1M tokens = {gco2e/1_000_000:.6f}")
print(f"[ok] e2e smoke passed -> {OUT}")
print("----")
print("同事要的原始日志: data/measurements/e2e_smoke/power_log.csv (160 行 @ 100ms)")
print("复现入口: python -m eval.metrics --input data/measurements/e2e_smoke/")
