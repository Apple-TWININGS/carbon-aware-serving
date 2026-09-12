"""在远端执行任意命令并回传输出（不上传任何文件）。

与 `remote_run.py` 的分工：后者"上传一个脚本再跑它"，本脚本只负责跑——
适合**多文件**场景（如 sweep 需要 serve_closed_loop.py 与 sweep_deadlines.py 同时在位）。

凭据走环境变量（同 remote_casb.py / remote_run.py）：
    CASB_SSH_HOST / CASB_SSH_PORT / CASB_SSH_USER / CASB_SSH_PASSWORD
"""
from __future__ import annotations

import os
import sys

import paramiko


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd = " ".join(sys.argv[1:])
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=os.environ["CASB_SSH_HOST"],
                port=int(os.environ.get("CASB_SSH_PORT", "22")),
                username=os.environ.get("CASB_SSH_USER", "root"),
                password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    print(f"[exec] {cmd}\n", flush=True)
    _, out, err = cli.exec_command(cmd, timeout=10800, get_pty=False)
    for line in iter(out.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()
    e = err.read().decode("utf-8", "replace")
    e = "\n".join(ln for ln in e.splitlines()
                  if "Loading weights" not in ln and ln.strip())
    if e:
        print(f"\n[stderr]\n{e[:3000]}")
    cli.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
