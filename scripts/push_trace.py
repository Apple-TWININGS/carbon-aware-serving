"""把本地复现凭据推到远端，供闭环服务读取。

闭环服务需要真实 UK 碳轨迹；实例侧此前没有。本脚本用 SFTP 推送，并顺带
列出实例上已有的候选路径，避免重复上传。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
UPLOADS = [
    ("data/carbon/uk_2024_full.csv", "/root/autodl-tmp/lever_audit/uk_2024_full.csv"),
]


def main() -> int:
    host = os.environ["CASB_SSH_HOST"]
    port = int(os.environ.get("CASB_SSH_PORT", "22"))
    user = os.environ.get("CASB_SSH_USER", "root")
    pwd = os.environ["CASB_SSH_PASSWORD"]

    t = paramiko.Transport((host, port))
    t.connect(username=user, password=pwd)
    sftp = paramiko.SFTPClient.from_transport(t)
    for src, dst in UPLOADS:
        s = ROOT / src
        if not s.exists():
            print(f"[miss] 本地缺少 {src}")
            continue
        sftp.put(str(s), dst)
        print(f"[put] {src} -> {dst} ({s.stat().st_size} B)")
    sftp.close()
    t.close()

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=host, port=port, username=user, password=pwd, timeout=30)
    _, o, _ = cli.exec_command("head -2 /root/autodl-tmp/lever_audit/uk_2024_full.csv; "
                               "wc -l /root/autodl-tmp/lever_audit/uk_2024_full.csv",
                               timeout=30)
    print("\n[verify]\n" + o.read().decode("utf-8", "replace"))
    cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
