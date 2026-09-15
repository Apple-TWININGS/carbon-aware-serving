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
    # Windows 控制台默认 GBK：远端脚本的汇总行里有 `⇒`（U+21D2）之类不在 GBK 的字符，
    # 直接写 stdout 会抛 UnicodeEncodeError —— 于是**远端成功、本地报错**，
    # 而且正好卡在最后几行（最该看到的那段）。reconfigure 一次即可。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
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
    # ⚠️ 必须取远端退出码。此前这里硬写 `return 0`，于是**远端脚本崩了本地也报成功**
    # （真机事故：P3 的 worker 抛 AttributeError，本地却看到 exit code 0）。
    # 本仓库的纪律是「失败要响亮」——拿不到退出码本身就当作失败。
    try:
        rc = out.channel.recv_exit_status()
    except Exception as exc:                                    # noqa: BLE001
        print(f"[warn] 拿不到远端退出码（{type(exc).__name__}: {exc}）——按失败处理")
        rc = 1
    if rc != 0:
        print(f"\n[remote exit code: {rc}] 远端脚本失败——上方输出是它的日志，"
              f"产物不可信（本仓库不写常量兜底）")
    cli.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
