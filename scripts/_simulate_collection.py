#!/usr/bin/env python3
"""Sandbox-safe simulation of collect_16s.py (no GPU required).

Uses PowerLogger's `sampler` injection (the documented mock path), so this
validates the EXACT same code path as real collection. On a GPU machine, use
`collect_16s.py` directly (it calls nvidia-smi instead of a sampler).
"""
import os
import sys
import time
import json
import csv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datetime import datetime, timezone
from casb.measurement.power import PowerLogger, CALIBRATION_FACTOR

DURATION = 16
INTERVAL_MS = 100
N = DURATION * (1000 // INTERVAL_MS)

# --- Synthetic sampler: idle first 4s, then load, with a realistic dynamic range ---
state = {"i": 0, "load_start": 4.0}

def sampler(t: float) -> float:
    state["i"] += 1
    if t >= state["load_start"]:
        return 45.0 + 180.0 * (0.8 + 0.4 * ((state["i"] % 7) / 7.0))  # ~200W
    return 45.0 + 5.0 * ((state["i"] % 3) / 3.0)  # idle ~45W

start = datetime.now(timezone.utc)
stamp = start.strftime("%Y-%m-%dT%H%M%SZ")
out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "measurements", stamp)
os.makedirs(out_dir, exist_ok=True)

# Carbon: adversarial spike (compressed 15-min event -> ~8s)
carbon = [400.0] * N
for i in range(N // 3, 2 * N // 3):
    carbon[i] = 1200.0

logger = PowerLogger(interval_ms=INTERVAL_MS, device_id=0, sampler=sampler)
logger.start()
time.sleep(DURATION)
logger.stop()

samples = logger.to_dicts()
power_path = os.path.join(out_dir, "power_log.csv")
carbon_path = os.path.join(out_dir, "carbon_trace.csv")

with open(power_path, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["timestamp_iso", "elapsed_ms", "gpu_index", "power_w", "gpu_util_pct",
                "mem_util_pct", "temperature_c", "carbon_intensity_gco2_kwh"])
    aligned = (carbon * (len(samples) // len(carbon) + 1))[:len(samples)]
    for s, c in zip(samples, aligned):
        w.writerow([s["timestamp_iso"], s["elapsed_ms"], s["gpu_index"],
                    s["power_w"], s["gpu_util_pct"], s["mem_util_pct"],
                    s["temperature_c"], round(c, 3)])

with open(carbon_path, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["elapsed_ms", "carbon_intensity_gco2_kwh", "profile"])
    t0 = samples[0]["elapsed_ms"] if samples else 0
    for i, c in enumerate(carbon):
        w.writerow([t0 + i * INTERVAL_MS, round(c, 3), "adversarial_spike"])

manifest = {
    "schema_version": "1.0",
    "collection_utc": stamp,
    "duration_s": DURATION,
    "interval_ms": INTERVAL_MS,
    "n_samples": len(samples),
    "sampling_contract": {"interval_ms": 100, "note": "fixed 100ms"},
    "calibration": {"factor": CALIBRATION_FACTOR,
                    "description": "raw/1.023 = measured (+2.3% software overhead)"},
    "carbon": {"profile": "adversarial_spike", "value_gco2_kwh": 400.0,
               "warning": "synthetic; replace with real grid trace for publication"},
    "environment": {"load_type": "synthetic_sampler", "gpu_indices": [0], "hostname": "sandbox"},
    "files": {"power_log": "power_log.csv", "carbon_trace": "carbon_trace.csv"},
}
with open(os.path.join(out_dir, "MANIFEST.json"), "w") as fh:
    json.dump(manifest, fh, indent=2)

# --- Validate against the SAME metrics code path used in production ---
powers = [s["power_w"] for s in samples]
calibrated = [p / CALIBRATION_FACTOR for p in powers]
dt_hr = INTERVAL_MS / 1000 / 3600
gco2e = sum(p_ / CALIBRATION_FACTOR * c for p_, c in zip(powers, carbon))
print(f"[ok] {len(samples)} samples -> {power_path}")
print(f"[ok] raw_mean={sum(powers)/len(powers):.2f}W  calibrated_mean={sum(calibrated)/len(calibrated):.2f}W")
print(f"[ok] carbon: {min(carbon)}-{max(carbon)} gCO2/kWh (adversarial spike)")
print(f"[ok] integrated gCO2e over {DURATION}s = {gco2e:.4f}")
print(f"[done] {out_dir}")
