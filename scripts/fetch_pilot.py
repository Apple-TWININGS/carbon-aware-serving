"""从实例取回本地缺失的小产物（只取 lever_audit 下、本项目自己的文件）。

为什么单独写：`scripts/fetch_audit.py` 的白名单只覆盖「产出的分析用凭据」，
`pilot.json` 这类中间/旁证文件不在其中，但它们属于本项目的溯源链，缺失会让
后续复核（如闭环折算的 pilot ON 时长）无法回溯。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import paramiko

ROOT = Path(__file__).resolve().parents[1]
# (远端路径, 本地路径)
PAIRS = [
    ("/root/autodl-tmp/lever_audit/pilot.json",
     "data/results/pilot_a800.json"),
]


def main() -> int:
    host = os.environ["CASB_SSH_HOST"]
    port = int(os.environ.get("CASB_SSH_PORT", "22"))
    user = os.environ.get("CASB_SSH_USER", "root")
    pwd = os.environ["CASB_SSH_PASSWORD"]

    t = paramiko.Transport((host, port))
    t.connect(username=user, password=pwd)
    sftp = paramiko.SFTPClient.from_transport(t)
    try:
        for rem, loc in PAIRS:
            dst = ROOT / loc
            if dst.exists():
                print(f"[skip] 本地已有 {loc}（{dst.stat().st_size} B）")
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            sftp.get(rem, str(dst))
            print(f"[get ] {rem} -> {loc} ({dst.stat().st_size} B)")
            try:
                json.loads(dst.read_text(encoding="utf-8"))
                print("       JSON 可解析 ✔")
            except Exception as e:  # noqa: BLE001
                print(f"       ⚠️ JSON 解析失败：{e}")
    finally:
        sftp.close()
        t.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
