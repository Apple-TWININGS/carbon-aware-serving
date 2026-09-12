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
    ("/root/autodl-tmp/lever_audit/closed_loop.json",
     "data/results/closed_loop_a800.json"),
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
        try:
            sftp.get(rem, str(dst))
            print(f"[get] {rem} -> {loc} ({dst.stat().st_size} B)")
            ok += 1
        except IOError as e:
            print(f"[miss] {rem}: {e}")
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
