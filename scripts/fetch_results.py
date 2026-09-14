"""从远端取回产物文件到本地，带回滚保护。

教训
----
早先的 `fetch_audit.py` 在远端文件不存在时，把**本地同名文件截断成 0 字节**——
因为它是先 `open(local,"w")` 再读远端。一次远端路径写错就毁掉本地已有产物。
本脚本一律先下到 `.part`，确认字节数非零且与远端 stat 一致后再替换。
"""
from __future__ import annotations

import os
import posixpath
import sys
from pathlib import Path

import paramiko

REMOTE_DIR = "/root/autodl-tmp/lever_audit"
ROOT = Path(__file__).resolve().parents[1]


def connect() -> paramiko.SSHClient:
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=os.environ["CASB_SSH_HOST"],
                port=int(os.environ.get("CASB_SSH_PORT", "22")),
                username=os.environ.get("CASB_SSH_USER", "root"),
                password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    return cli


def fetch(names: list[str], dest_dir: Path) -> int:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cli = connect()
    rc = 0
    try:
        sftp = cli.open_sftp()
        try:
            for name in names:
                remote = posixpath.join(REMOTE_DIR, name)
                local = dest_dir / posixpath.basename(name)
                part = local.with_suffix(local.suffix + ".part")
                try:
                    st = sftp.stat(remote)
                except OSError:
                    print(f"[fetch] 远端不存在，**保持本地不动**：{remote}")
                    rc = 1
                    continue
                if st.st_size <= 0:
                    print(f"[fetch] 远端是 0 字节，跳过：{remote}")
                    rc = 1
                    continue
                sftp.get(remote, str(part))
                got = part.stat().st_size
                if got != st.st_size:
                    print(f"[fetch] 字节数不符（远端 {st.st_size} / 本地 {got}），"
                          f"丢弃：{name}")
                    part.unlink(missing_ok=True)
                    rc = 1
                    continue
                part.replace(local)          # 原子替换，中途失败不会毁掉旧文件
                print(f"[fetch] {name}  {got} B  ->  {local}")
        finally:
            sftp.close()
    finally:
        cli.close()
    return rc


def main() -> int:
    names = sys.argv[1:]
    if not names:
        print(__doc__)
        return 2
    dest = ROOT / "data/results" if "--flat" not in names else ROOT / "remote_results"
    names = [n for n in names if n != "--flat"]
    return fetch(names, dest)


if __name__ == "__main__":
    raise SystemExit(main())
