#!/usr/bin/env python3
"""采集 16 秒原始 GPU 功耗日志 —— 论文 Table 1 复现的地面真值。

产出（时间戳目录，自描述、可复现）：
    data/measurements/<UTC>/
        power_log.csv       # 160 行 @ 100ms：timestamp, elapsed_ms, gpu, power_w, ...
        carbon_trace.csv    # 与 power_log 同时间网格对齐的碳强度
        MANIFEST.json       # 采样契约 / 校准系数 / 碳源 / 环境 / 命令行

采样契约（审稿人/同事会逐项核对，勿改；改则升 schema_version）：
    interval_ms = 100            # 固定 100ms，匹配 PDU/Yokogawa 参考
    duration_s   = 16            # 对应"16 秒原始日志"
    power_w      = nvidia-smi --query-gpu=power.draw (瞬时)
    校准         = raw / 1.023   # -2.3% 软件偏高 (Sec 8.1, Yokogawa)
    gCO2e        = Σ power_measured(t) * C(t) * dt_hr

用法:
    python scripts/collect_16s.py                       # 默认 16s 空载+合成负载
    python scripts/collect_16s.py --load                # 带合成 GPU 负载（动态范围更真实）
    python scripts/collect_16s.py --carbon-profile adversarial_spike
    python scripts/collect_16s.py --out data/measurements

无 GPU 环境（沙盒/CI）会自动降级为合成采样器，保证 CSV/MANIFEST 结构
与真实采集完全一致 —— 真实机器上用 nvidia-smi，两者产出同 schema。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from casb.measurement.power import (  # noqa: E402
    PowerLogger, CALIBRATION_FACTOR, SAMPLE_INTERVAL_MS, STATUS_OK,
)
from casb.measurement.env import (  # noqa: E402
    collect as collect_env_fingerprint, summarize as summarize_env_fingerprint,
)

SCHEMA_VERSION = "1.1"
# ⚠️ schema 版本从 1.0 升到 1.1：MANIFEST.environment 新增了环境指纹
# （env_hash / q_hash / state_hash / invariants / state）与同目录的 ENV.json。
# 按本目录 README 的约定，结构变化必须升版本，消费方才知道要不要重解析。


def detect_gpus():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
        return [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
    except Exception:
        return []


def make_synthetic_load(duration_s: int):
    """后台线程跑轻量矩阵乘，让功耗非恒定（调度器才有东西可响应）。"""
    def _run():
        try:
            import torch
            if torch.cuda.is_available():
                dev = torch.device("cuda:0")
                a = torch.randn(2048, 2048, device=dev)
                b = torch.randn(2048, 2048, device=dev)
                end = time.time() + duration_s
                while time.time() < end:
                    a = torch.matmul(a, b)
                return "cuda_matmul"
        except ImportError:
            pass
        import numpy as np
        a = np.random.randn(512, 512); b = np.random.randn(512, 512)
        end = time.time() + duration_s
        while time.time() < end:
            a = a @ b
        return "cpu_matmul"
    return _run


def build_carbon_profile(n_samples: int, profile: str, base: float):
    """构造与采样同网格对齐的碳强度序列。"""
    if profile == "adversarial_spike":
        # 压缩版"15 分钟风电突变"：中间 1/3 时段碳强度 ×3
        carbon = [base] * n_samples
        for i in range(n_samples // 3, 2 * n_samples // 3):
            carbon[i] = base * 3.0
    elif profile == "uk_grid":
        import math
        carbon = [base * (1 + 0.4 * math.sin(2 * math.pi * i / max(n_samples, 1)))
                  for i in range(n_samples)]
    else:  # flat
        carbon = [base] * n_samples
    return carbon


def main():
    ap = argparse.ArgumentParser(description="采集 16 秒原始功耗日志（CASB 复现地面真值）")
    ap.add_argument("--duration", type=int, default=16)
    ap.add_argument("--interval-ms", type=int, default=SAMPLE_INTERVAL_MS)
    ap.add_argument("--load", action="store_true", help="采集期间跑合成 GPU/CPU 负载")
    ap.add_argument("--out", default="data/measurements")
    ap.add_argument("--carbon-profile", default="flat",
                    choices=["flat", "uk_grid", "adversarial_spike"])
    ap.add_argument("--carbon-value", type=float, default=400.0)
    args = ap.parse_args()

    if args.interval_ms != SAMPLE_INTERVAL_MS:
        print(f"[warn] interval_ms={args.interval_ms} != 规范 {SAMPLE_INTERVAL_MS}，"
              f"请升级 schema_version", flush=True)

    start = datetime.now(timezone.utc)
    stamp = start.strftime("%Y-%m-%dT%H%M%SZ")
    out_dir = os.path.abspath(os.path.join(args.out, stamp))
    os.makedirs(out_dir, exist_ok=True)

    gpu_indices = detect_gpus()
    n_samples = args.duration * (1000 // args.interval_ms)
    carbon = build_carbon_profile(n_samples, args.carbon_profile, args.carbon_value)

    print(f"[init] UTC={stamp} dur={args.duration}s int={args.interval_ms}ms "
          f"gpus={gpu_indices} load={args.load} carbon={args.carbon_profile}", flush=True)

    # 真实机器走 nvidia-smi（sampler=None）；无 GPU 自动合成（见 PowerLogger 兜底）
    logger = PowerLogger(interval_ms=args.interval_ms, device_id=0,
                         gpu_indices=gpu_indices or [0], sampler=None)
    logger.start()

    load_type = "none"
    if args.load and args.duration > 4:
        import threading
        t = threading.Thread(target=make_synthetic_load(args.duration - 4), daemon=True)
        t.start()
        load_type = "synthetic"
    time.sleep(args.duration)
    logger.stop()

    samples = logger.to_dicts()
    print(f"[done] {len(samples)} samples", flush=True)

    # ---- 写盘前的完整性门禁 ----
    # 为什么是"直接拒绝"而不是"多写一列 status":
    #   power_log.csv 的表头是 eval/metrics.py 的输入契约, 它按列名取
    #   `float(r["power_w"])` 直接算碳排 —— 多一列 status 它**根本不会读**。
    #   所以只要把 read_failed 采到的 0.0 写进去, 下游就会算出一个"完美零碳"的
    #   结果, 而失败这件事在另一个模块里彻底丢失。
    #   宁可在这里大声失败, 也不产出一份"看起来正常、实际不可用"的复现凭证。
    bad = [s for s in samples if s.get("status", STATUS_OK) != STATUS_OK]
    if bad:
        raise SystemExit(
            "[abort] %d/%d 个采样点状态非 ok(%s)。这类 CSV 一旦落盘, 下游会把它当成"
            "有效功耗并算出 0 碳排。已拒绝写出 %s —— 请重跑, 或修好采样环境后重来。"
            % (len(bad), len(samples),
               "、".join(sorted({str(s.get("status")) for s in bad})), out_dir))

    # ---- power_log.csv（规范 schema）----
    power_path = os.path.join(out_dir, "power_log.csv")
    with open(power_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["timestamp_iso", "elapsed_ms", "gpu_index", "power_w", "gpu_util_pct",
                    "mem_util_pct", "temperature_c", "carbon_intensity_gco2_kwh"])
        aligned = (carbon * (len(samples) // len(carbon) + 1))[:len(samples)]
        for s, c in zip(samples, aligned):
            w.writerow([s["timestamp_iso"], s["elapsed_ms"], s["gpu_index"],
                        round(s["power_w"], 3), s.get("gpu_util_pct", ""),
                        s.get("mem_util_pct", ""), s.get("temperature_c", ""), round(c, 3)])

    # ---- carbon_trace.csv（独立文件，供 eval 脚本读取）----
    # 约定：elapsed_ms 从 0 起步、步长 interval_ms，与 power_log 行索引严格对齐
    # （第 i 行功耗 <-> 第 i 个碳强度），metrics 按行索引累加，无查表误差。
    with open(os.path.join(out_dir, "carbon_trace.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["elapsed_ms", "carbon_intensity_gco2_kwh", "profile"])
        for i, c in enumerate(carbon):
            w.writerow([i * args.interval_ms, round(c, 3), args.carbon_profile])

    # ---- 环境指纹（让"两张同型号卡采到的 CSV"也能比对）----
    # 为什么必须有：MANIFEST 此前只记 load_type/gpu_indices/hostname/cmdline，
    # 于是两份 CSV 对不上时无从判断——ECC 开没开、VBIOS 哪一版、GPU 挂在哪个
    # NUMA node、PCIe 是否掉宽。这些全在指纹里，且**不变量**与**遥测**分开哈希。
    env_doc = collect_env_fingerprint()
    with open(os.path.join(out_dir, "ENV.json"), "w", encoding="utf-8") as fh:
        json.dump(env_doc, fh, indent=1, ensure_ascii=False)
    print(f"[env] {summarize_env_fingerprint(env_doc).splitlines()[0]}", flush=True)

    # ---- MANIFEST.json（完整可复现元数据）----
    powers = [s["power_w"] for s in samples]
    calibrated = [p / CALIBRATION_FACTOR for p in powers]
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "collection_utc": stamp,
        "duration_s": args.duration,
        "interval_ms": args.interval_ms,
        "n_samples": len(samples),
        "sampling_contract": {"interval_ms": SAMPLE_INTERVAL_MS,
                              "note": "100ms 固定；改动须升 schema_version"},
        "calibration": {
            "factor": CALIBRATION_FACTOR,
            "description": "raw/1.023 = measured（+2.3% 软件偏高，Yokogawa 校准)",
            "applies_to": "power_w 列",
        },
        "carbon": {
            "profile": args.carbon_profile,
            "value_gco2_kwh": args.carbon_value,
            "source": "synthetic_aligned" if args.carbon_profile != "flat" else "constant",
            "warning": "非真实电网 trace；发表前须替换为 Elexon/CAISO/RTE 5 分钟数据",
        },
        "environment": {
            "load_type": load_type,
            "gpu_indices": gpu_indices,
            "hostname": os.uname().nodename if hasattr(os, "uname") else "unknown",
            "cmdline": " ".join(sys.argv),
            # —— 环境指纹（见 casb/measurement/env.py）——
            "env_hash": env_doc["env_hash"],
            "q_hash": env_doc["q_hash"],
            "state_hash": env_doc["state_hash"],
            "hash_scheme": env_doc["hash_scheme"],
            "gpu_available": env_doc["gpu_available"],
            "invariants": env_doc["invariants"],
            "state": env_doc["state"],
            "sources": env_doc["sources"],
            "full_fingerprint": "ENV.json",
        },
        "files": {"power_log": "power_log.csv", "carbon_trace": "carbon_trace.csv",
                  "environment": "ENV.json"},
    }
    with open(os.path.join(out_dir, "MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    if powers:
        print(f"[summary] raw_mean={sum(powers)/len(powers):.2f}W "
              f"calibrated_mean={sum(calibrated)/len(calibrated):.2f}W "
              f"min={min(powers):.2f}W max={max(powers):.2f}W", flush=True)
        print(f"[summary] carbon: {args.carbon_profile} "
              f"({min(carbon):.1f} - {max(carbon):.1f} gCO2/kWh)", flush=True)
    print(f"[out] {out_dir}", flush=True)
    print("[next] python -m eval.metrics --input <上述目录>  # 复现 gCO2e/token", flush=True)


if __name__ == "__main__":
    main()
