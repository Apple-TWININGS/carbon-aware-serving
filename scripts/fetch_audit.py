#!/usr/bin/env python3
"""从远端取回 lever audit 产物到本地 data/results/。

凭据走环境变量（同 remote_casb.py / remote_run.py）：
    CASB_SSH_HOST / CASB_SSH_PORT / CASB_SSH_USER / CASB_SSH_PASSWORD
"""
import json
import os
import sys
from pathlib import Path

import paramiko

FILES = [
    ("/root/autodl-tmp/lever_audit/audit_ext.json",
     "data/results/sweep_ext_a800.json"),
    ("/root/autodl-tmp/lever_audit/power_states.json",
     "data/results/power_states_a800.json"),
    ("/root/autodl-tmp/lever_audit/wake_cost.json",
     "data/results/wake_cost_a800.json"),
    ("/root/autodl-tmp/lever_audit/consolidation.json",
     "data/results/consolidation_a800.json"),
    ("/root/autodl-tmp/lever_audit/coldstart.json",
     "data/results/coldstart_a800.json"),
    ("/root/autodl-tmp/lever_audit/coldstart_variants.json",
     "data/results/coldstart_variants_a800.json"),
    ("/root/autodl-tmp/lever_audit/fast_wake.json",
     "data/results/fast_wake_a800.json"),
    ("/root/autodl-tmp/lever_audit/power_cap.json",
     "data/results/power_cap_a800.json"),
    ("/root/autodl-tmp/lever_audit/capability_probe.json",
     "data/results/capability_probe_a800.json"),
    ("/root/autodl-tmp/lever_audit/context_residual.json",
     "data/results/context_residual_a800.json"),
    ("/root/autodl-tmp/lever_audit/cl_duty.json",
     "data/results/cl_duty_a800.json"),
    ("/root/autodl-tmp/lever_audit/cl_stz.json",
     "data/results/cl_stz_a800.json"),
    # 四个待跑实验的产物（见 EXPERIMENTS.md）。远端默认 --out 名与这里一一对应；
    # 本地落地名与 eval/*.py 及 eval/canonical.py::PENDING_EXPERIMENTS 一致。
    ("/root/autodl-tmp/lever_audit/load_regime.json",
     "data/results/load_regime_a800.json"),      # E1 σ(λ)
    ("/root/autodl-tmp/lever_audit/node_power.json",
     "data/results/node_power_a800.json"),       # E2 节点级功耗
    ("/root/autodl-tmp/lever_audit/vllm_levers.json",
     "data/results/vllm_levers_a800.json"),      # E3 vLLM 层级
    ("/root/autodl-tmp/lever_audit/repeat.json",
     "data/results/repeat_a800.json"),           # E4 可重复性
    # 探针产物：不属于 E1–E5，但被论文的方法学一节（§4.1 采样间隔）直接引用
    ("/root/autodl-tmp/lever_audit/power_decay.json",
     "data/results/power_decay.json"),           # 重负载后回地板需要多久
    ("/root/autodl-tmp/lever_audit/sampling_rate.json",
     "data/results/sampling_rate.json"),         # 采样频率敏感性
    ("/root/autodl-tmp/lever_audit/gap_power.json",
     "data/results/gap_power_a800.json"),        # P3 间隙功率轨迹（低 λ 残差的机理）
]

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    host = os.environ["CASB_SSH_HOST"]
    port = int(os.environ.get("CASB_SSH_PORT", "22"))
    user = os.environ.get("CASB_SSH_USER", "root")
    pwd = os.environ["CASB_SSH_PASSWORD"]

    t = paramiko.Transport((host, port))
    t.connect(username=user, password=pwd)
    sftp = paramiko.SFTPClient.from_transport(t)
    ok = 0
    for rem, loc in FILES:
        dst = ROOT / loc
        dst.parent.mkdir(parents=True, exist_ok=True)
        # ⚠️ 必须先传到临时文件、成功后再替换。
        #
        # 直接 sftp.get(rem, dst) 在远端文件缺失时会**先把本地文件截成 0 字节**
        # 再抛 IOError —— 于是取回失败静默毁掉了本地已有的证据。本仓库真的踩过：
        # data/results/closed_loop_a800.json 被截为 0 字节，只能从 git 恢复。
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            sftp.get(rem, str(tmp))
            tmp.replace(dst)
            print(f"[get] {rem} -> {loc} ({dst.stat().st_size} B)")
            ok += 1
        except IOError as e:
            print(f"[miss] {rem}: {e}（本地文件保持不变）")
            if tmp.exists():
                tmp.unlink()
    sftp.close()
    t.close()

    ext = ROOT / "data/results/sweep_ext_a800.json"
    if ext.exists():
        d = json.loads(ext.read_text(encoding="utf-8"))
        print(f"\nidle_W = {d['idle_W']:.2f}")
        hdr = ("kind", "dtype", "B", "pchars", "out", "tok/s", "loadW", "dJ/tok")
        print("{:<11}{:<10}{:>5}{:>8}{:>5}{:>10}{:>9}{:>9}".format(*hdr))
        for r in d["rows"]:
            print("{:<11}{:<10}{:>5}{:>8}{:>5}{:>10.1f}{:>9.2f}{:>9.4f}".format(
                r["kind"], r["dtype"], r["batch"], r["prompt_chars"],
                r["new_tokens"], r["tok_per_s"], r["load_W"],
                r["delta_J_per_token"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
