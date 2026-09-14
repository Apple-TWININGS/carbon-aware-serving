"""脱离会话地在远端启动一个长任务，然后立刻返回。

为什么需要它
------------
`remote_exec.py` 是同步的：SSH 会话活着的时候一切正常，但一旦**本机**断网、
休眠、断电，SSH 断开 → 远端 shell 收到 SIGHUP → 子进程被杀。

这个坑已经真实发生过一次：24h 视界那轮跑了约 20 分钟，用户本机断电，
`long_homog.json` 写完、后两个配置全丢。

所以长任务一律走这里：`setsid nohup ... &` 之后立即断开，
后续用 remote_tail.py 轮询日志 / 产物。

用法
----
    python scripts/remote_launch.py --script remote/sweep_hetero_long.sh \
        --args 24 1995 240 --log /root/autodl-tmp/lever_audit/long.log
"""

from __future__ import annotations

import argparse
import os
import posixpath
import sys
from pathlib import Path

import paramiko

REMOTE_DIR = "/root/autodl-tmp/lever_audit"


def connect() -> "paramiko.SSHClient":
    """与 remote_exec.py / remote_run.py 同一套环境变量凭据。"""
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=os.environ["CASB_SSH_HOST"],
                port=int(os.environ.get("CASB_SSH_PORT", "22")),
                username=os.environ.get("CASB_SSH_USER", "root"),
                password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    return cli


def run(cli: "paramiko.SSHClient", cmd: str, timeout: int = 300) -> str:
    _, out, err = cli.exec_command(cmd, timeout=timeout)
    text = out.read().decode("utf-8", "replace")
    e = err.read().decode("utf-8", "replace")
    if e.strip():
        sys.stderr.write(f"[remote stderr] {e.strip()[:500]}\n")
    return text


def run_detached(cli: "paramiko.SSHClient", cmd: str, settle_s: float = 8.0) -> str:
    """发一条会 fork 出后台进程的命令，然后**不去等 EOF**。

    为什么不能直接 `out.read()`：脱离会话的子进程即便重定向了 stdout/stderr，
    SSH 通道仍可能因它而保持打开，`read()` 于是一直阻塞到调用方超时——而那时
    任务其实**已经正常启动了**（本文件第一版就是这样误报超时的）。
    这里只读一小段时间，拿不到尾巴就直接关通道；setsid + nohup 保证关通道不会
    波及后台任务。
    """
    chan = cli.get_transport().open_session()
    chan.settimeout(settle_s)
    chan.exec_command(cmd)
    buf = b""
    try:
        while True:
            chunk = chan.recv(4096)
            if not chunk:
                break
            buf += chunk
    except Exception:  # socket.timeout 等：够用就行，不追 EOF
        pass
    chan.close()
    return buf.decode("utf-8", "replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", required=True, help="本地脚本路径，会被上传到远端 lever_audit/")
    ap.add_argument("--also", nargs="*", default=[],
                    help="随脚本一起上传的依赖文件（如 serve_closed_loop.py）")
    ap.add_argument("--args", nargs="*", default=[], help="传给脚本的参数")
    ap.add_argument("--log", default=f"{REMOTE_DIR}/launch.log", help="远端日志路径")
    ap.add_argument("--tag", default=None, help="日志里显示的名字，默认取脚本名")
    a = ap.parse_args()

    local = Path(a.script)
    if not local.is_file():
        print(f"[launch] 找不到本地脚本：{local}", file=sys.stderr)
        return 2
    deps = [Path(p) for p in a.also]
    for d in deps:
        if not d.is_file():
            print(f"[launch] 找不到依赖：{d}", file=sys.stderr)
            return 2
    name = a.tag or local.name
    remote = posixpath.join(REMOTE_DIR, local.name)

    cli = connect()
    try:
        sftp = cli.open_sftp()
        try:
            for d in deps:
                sftp.put(str(d), posixpath.join(REMOTE_DIR, d.name))
                print(f"[launch] 已上传依赖 {d.name}", flush=True)
            sftp.put(str(local), remote)
        finally:
            sftp.close()
        print(f"[launch] 已上传 {local.name} -> {remote}", flush=True)

        # 归一化行尾：本机写出来的是 CRLF，bash 会因为 \r 报 "command not found"。
        for f in [local.name, *(d.name for d in deps)]:
            run(cli, f"sed -i 's/\\r$//' {posixpath.join(REMOTE_DIR, f)}")
        run(cli, f"chmod +x {remote}")

        argv = " ".join(a.args)
        # setsid 让进程进入新会话（脱离控制终端，收不到 SIGHUP）；
        # nohup 再挡一层；</dev/null 断开 stdin，避免读到自己消失的管道。
        cmd = (
            f"cd {REMOTE_DIR} && setsid nohup bash {posixpath.basename(remote)} {argv} "
            f"> {a.log} 2>&1 < /dev/null & echo LAUNCHED $!"
        )
        out = run_detached(cli, cmd)
        print(f"[launch] {name} 已脱离会话启动 -> 日志 {a.log}", flush=True)
        print(f"[launch] {out.strip()}", flush=True)

        ps = run(cli, "ps -eo pid,etimes,cmd | grep -E 'sweep_hetero|serve_closed_loop' | grep -v grep")
        print("[launch] 当前相关进程：", flush=True)
        print(ps.strip() or "  (无)", flush=True)
    finally:
        cli.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
