"""把若干本地文件推到远端目录（不执行）。

为什么需要它：`scripts/remote_run.py` 只上传**一个**文件然后立刻运行它；
而多文件场景（例如 E4 要 spawn 同目录的 `serve_closed_loop.py`，
或 E1/E3/E4 要一起就位再逐个跑）缺一个纯上传工具。`remote_exec.py`
的 docstring 把这个场景记为"多文件"，但没有配套的上传方。

用法
----
    python scripts/push_files.py <远端目录> <本地文件> [<本地文件> ...]
    python scripts/push_files.py /root/autodl-tmp/lever_audit remote/repeat_and_ci.py remote/serve_closed_loop.py

幂等：远端同名文件大小一致则跳过（`--force` 强制覆盖）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko


def main() -> int:
    argv = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv
    if len(argv) < 2:
        print(__doc__)
        return 2
    remote_dir = argv[0].rstrip("/")
    locals_ = [Path(p) for p in argv[1:]]

    host = os.environ["CASB_SSH_HOST"]
    port = int(os.environ.get("CASB_SSH_PORT", "22"))
    user = os.environ.get("CASB_SSH_USER", "root")
    pwd = os.environ["CASB_SSH_PASSWORD"]

    t = paramiko.Transport((host, port))
    t.connect(username=user, password=pwd)
    sftp = paramiko.SFTPClient.from_transport(t)
    rc = 0
    try:
        for src in locals_:
            if not src.exists():
                print(f"[miss] 本地没有 {src}")
                rc = 1
                continue
            dst = f"{remote_dir}/{src.name}"
            if not force:
                try:
                    if sftp.stat(dst).st_size == src.stat().st_size:
                        print(f"[skip] {src.name} 远端大小一致（{src.stat().st_size} B）")
                        continue
                except IOError:
                    pass
            sftp.put(str(src), dst)
            print(f"[put ] {src} -> {dst} ({src.stat().st_size} B)")
    finally:
        sftp.close()
        t.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
