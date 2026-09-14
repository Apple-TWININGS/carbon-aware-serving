#!/usr/bin/env python3
"""实例级冷启动探针：从容器内部回溯启动时间线，并测到「可服务」。

为什么需要回溯
--------------
AutoDL 普通容器实例**没有 API、没有开机钩子**，所以无法在开机瞬间自动打点。
但容器内的两个事实可以事后取证：

  1. `ps -o lstart= -p 1` —— **PID 1（容器 init）的启动墙钟时间**
  2. `/proc/self/stat` 的第 22 字段 —— 本进程的启动时刻（自 boot 起的 tick）

把它与我这一侧观测到的「SSH 端口何时打开」结合，就能拆出：

    power_on（用户在控制台点击）
        │   ← 这一段**测不到**（云侧调度，无 API 时间戳）
        ▼
    容器 init  ← 由 (1) 回溯得到
        │   ← **本脚本测这一段**（容器启动 → SSH 可达 → 可服务）
        ▼
    SSH 可达
        │
        ▼
    首个 token（进程冷启动，已另有实测 11.55 s）

诚实地讲：**云侧调度那一段仍然测不到**，只能在报告里标为未测。
但「容器启动 → 可服务」这一段是全新的、可测的。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def sh(cmd: str) -> str:
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
    return (r.stdout + r.stderr).strip()


def container_init_time() -> dict:
    """回溯容器 init 的启动时刻。"""
    out = {"pid1_lstart": None, "pid1_uptime_s": None,
           "pid1_raw": sh("ps -o lstart= -p 1"),
           "proc_uptime": None, "host_uptime_s": None}
    txt = out["pid1_raw"]
    if txt:
        try:
            dt = datetime.strptime(txt, "%a %b %d %H:%M:%S %Y")
            out["pid1_lstart_epoch"] = dt.timestamp()
            out["pid1_lstart_iso"] = dt.isoformat()
        except Exception as e:  # noqa: BLE001
            out["parse_error"] = str(e)
    # 主机 uptime（容器共享内核，这个是宿主的，仅作参考）
    up = sh("cat /proc/uptime").split()
    if up:
        out["host_uptime_s"] = float(up[0])
    # PID 1 的运行时长（etimes，秒）—— 比解析日期更直接
    et = sh("ps -o etimes= -p 1").strip()
    if et.isdigit():
        out["pid1_uptime_s"] = int(et)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/instance_coldstart.json")
    args = ap.parse_args()

    t_probe_start = time.time()
    print("=" * 78)
    print("实例级冷启动探针")
    print("=" * 78)

    init = container_init_time()
    print(f"  容器 init (PID 1) 启动: {init.get('pid1_lstart_iso') or init['pid1_raw']}")
    print(f"  PID 1 已运行: {init.get('pid1_uptime_s')} s")
    print(f"  主机 uptime（共享内核，非本容器）: {init.get('host_uptime_s')} s")
    print(f"  探针启动时刻: {datetime.now().isoformat()}")
    print()

    # 测到「可服务」：复用与冷启动分解同一套阶段打点
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.zeros(1, device="cuda:0")
    torch.cuda.synchronize()
    t_ctx = time.time()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t_tok = time.time()

    m = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    m.eval()
    torch.cuda.synchronize()
    t_model = time.time()

    enc = tok("hello", return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        m.generate(**enc, max_new_tokens=1, do_sample=False,
                   pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    t_first = time.time()

    res = {
        "init": init,
        "probe_wall_start": t_probe_start,
        "phases_s": {"context": t_ctx - t0, "tokenizer": t_tok - t_ctx,
                     "weights": t_model - t_tok, "first_token": t_first - t_model},
        "from_probe_to_serving_s": t_first - t_probe_start,
        "note": ("云侧调度那一段（用户在控制台点开机 → 容器 init）无法从容器内测量，"
                 "本文件只覆盖 容器 init → 可服务 这一段。"),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    ph = res["phases_s"]
    print(f"  探针 → 可服务: {res['from_probe_to_serving_s']:.2f} s")
    print(f"    （上下文 {ph['context']:.2f} / tokenizer {ph['tokenizer']:.2f} / "
          f"权重 {ph['weights']:.2f} / 首 token {ph['first_token']:.2f}）")
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
