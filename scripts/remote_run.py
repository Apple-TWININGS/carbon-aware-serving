#!/usr/bin/env python3
"""把本地文件传到远端并执行，回传输出。

用法：
    python scripts/remote_run.py <本地脚本> [远端目录] [-- args...]

凭据走环境变量（同 remote_casb.py）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko


def connect_sftp():
    t = paramiko.Transport((os.environ["CASB_SSH_HOST"],
                            int(os.environ.get("CASB_SSH_PORT", "22"))))
    t.connect(username=os.environ.get("CASB_SSH_USER", "root"),
              password=os.environ["CASB_SSH_PASSWORD"])
    return t, paramiko.SFTPClient.from_transport(t)


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    local = Path(sys.argv[1]).resolve()
    remote_dir = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") \
        else "/root/autodl-tmp/lever_audit"
    extra = []
    if "--" in sys.argv:
        extra = sys.argv[sys.argv.index("--") + 1:]

    t, sftp = connect_sftp()
    try:
        sftp.stat(remote_dir)
    except IOError:
        # 逐级创建
        parts = remote_dir.strip("/").split("/")
        cur = ""
        for p in parts:
            cur += "/" + p
            try:
                sftp.stat(cur)
            except IOError:
                sftp.mkdir(cur)
    remote_path = f"{remote_dir}/{local.name}"
    sftp.put(str(local), remote_path)
    sftp.close()
    t.close()
    print(f"[up] {local.name} -> {remote_path}\n", flush=True)

    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=os.environ["CASB_SSH_HOST"],
                port=int(os.environ.get("CASB_SSH_PORT", "22")),
                username=os.environ.get("CASB_SSH_USER", "root"),
                password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    cmd = (f"cd {remote_dir} && PYTHONUNBUFFERED=1 "
           f"/root/miniconda3/bin/python {remote_path} " + " ".join(extra))
    print(f"[run] {cmd}\n", flush=True)
    _, out, err = cli.exec_command(cmd, timeout=3600, get_pty=False)
    for line in iter(out.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    e = err.read().decode("utf-8", "replace")
    if e.strip():
        print(f"\n[stderr]\n{e}")
    cli.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
