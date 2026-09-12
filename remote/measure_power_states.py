#!/usr/bin/env python3
"""测量加速卡在各电源状态下的功率，为「占空比 / 休眠」杠杆定标。

为什么必须测这个
----------------
在到达率 λ 固定的系统里，每 token 的总能耗是

    E/N = P_idle/λ + Δe(B)

空闲项 P_idle/λ **与 batch 无关**（时间跨度被 λ 锁死）。当 λ 较低时它远大于 Δe，
因此 batch 杠杆对**系统**碳几乎无能为力——真正能动这一项的是 (a) 提高 λ（合并负载）
或 (b) 在空闲期让卡进入更低功率状态。

本脚本测出 P_idle 与各种「停机」状态下的实际功率，用于判断 (b) 的空间有多大。

状态
----
  S_context  进程已初始化 CUDA，但未加载模型
  S_loaded   模型已加载，无请求
  S_empty    释放显存缓存并静置
  S_after    长时间静置（判断是否会自动降频/降功率）
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path

QUERY = ["nvidia-smi", "--query-gpu=power.draw,clocks.sm,clocks.mem,temperature.gpu,"
                          "utilization.gpu", "--format=csv,noheader,nounits"]


def sample(seconds: float, interval: float = 0.25) -> dict:
    rows = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        try:
            line = subprocess.run(QUERY, capture_output=True, text=True,
                                  timeout=5).stdout.strip().splitlines()[0]
            p = [x.strip() for x in line.split(",")]
            rows.append({"power_W": float(p[0]), "sm_mhz": float(p[1]),
                         "mem_mhz": float(p[2]), "temp_C": float(p[3]),
                         "util_pct": float(p[4])})
        except Exception:
            pass
        time.sleep(interval)
    if not rows:
        return {"n": 0}
    out = {"n": len(rows)}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[f"{k}_median"] = statistics.median(v)
        out[f"{k}_min"] = min(v)
    return out


def power_limit_info() -> dict:
    try:
        o = subprocess.run(["nvidia-smi", "-q", "-d", "POWER"],
                           capture_output=True, text=True, timeout=10).stdout
    except Exception as e:
        return {"error": str(e)}
    info = {}
    for line in o.splitlines():
        s = line.strip()
        for key in ("Power Limit", "Default Power Limit", "Min Power Limit",
                    "Max Power Limit", "Enforced Power Limit"):
            if s.startswith(key):
                info[key] = s.split(":", 1)[1].strip()
    return info


def try_power_limit(watts: int) -> str:
    try:
        r = subprocess.run(["nvidia-smi", "-pl", str(watts)],
                           capture_output=True, text=True, timeout=10)
        return (r.stdout + r.stderr).strip() or f"exit {r.returncode}"
    except Exception as e:
        return str(e)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/power_states.json")
    ap.add_argument("--settle", type=float, default=20.0)
    args = ap.parse_args()

    res: dict = {"states": {}, "power_limit": power_limit_info()}

    print("[S0] 进程启动、尚未 import torch …", flush=True)
    res["states"]["S_process_start"] = sample(8.0)
    print(f"     {res['states']['S_process_start'].get('power_W_median'):.2f} W", flush=True)

    print("[S1] 初始化 CUDA 上下文 …", flush=True)
    import torch
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    res["states"]["S_context"] = sample(args.settle)
    print(f"     {res['states']['S_context'].get('power_W_median'):.2f} W", flush=True)

    print("[S2] 加载模型后静置 …", flush=True)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()
    res["states"]["S_loaded"] = sample(args.settle)
    print(f"     {res['states']['S_loaded'].get('power_W_median'):.2f} W", flush=True)

    print("[S3] 释放并静置 …", flush=True)
    del model
    torch.cuda.empty_cache()
    res["states"]["S_empty"] = sample(args.settle)
    print(f"     {res['states']['S_empty'].get('power_W_median'):.2f} W", flush=True)

    print(f"[S4] 长静置 {args.settle * 3:.0f}s …", flush=True)
    res["states"]["S_long_idle"] = sample(args.settle * 3)
    print(f"     {res['states']['S_long_idle'].get('power_W_median'):.2f} W", flush=True)

    # 能否限制功率？这决定了「降功率」这条通道是否存在
    lo = res["power_limit"].get("Min Power Limit", "")
    if lo:
        try:
            w = int(float(lo.split()[0]))
            res["pl_attempt"] = try_power_limit(w)
            res["states"]["S_power_limited"] = sample(15.0)
            print(f"[PL] 限制到 {w} W → "
                  f"{res['states']['S_power_limited'].get('power_W_median'):.2f} W",
                  flush=True)
        except Exception as e:
            res["pl_attempt"] = f"parse fail: {e}"

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[write] {out}", flush=True)

    print(f"\n{'状态':>16}{'功率中位':>11}{'最小':>9}{'SM MHz':>9}{'利用率':>8}")
    for k, v in res["states"].items():
        if not v.get("n"):
            continue
        print(f"{k:>16}{v['power_W_median']:>10.2f}W{v['power_W_min']:>8.2f}W"
              f"{v['sm_mhz_median']:>9.0f}{v['util_pct_median']:>7.0f}%")
    print(f"\n功率限制: {res.get('power_limit')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
