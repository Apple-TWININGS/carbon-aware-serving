#!/usr/bin/env python3
"""CASB 远程数据助手：从 AutoDL 实例做只读盘点 / 对比 / 拉取。

凭据一律从环境变量读取，**不写入仓库**：

    export CASB_SSH_HOST=...        # 实例地址
    export CASB_SSH_PORT=...        # 端口
    export CASB_SSH_USER=root
    export CASB_SSH_PASSWORD=...    # 密码

用法：

    python scripts/remote_casb.py survey     # 只读盘点（GPU / 进程 / 目录 / 磁盘）
    python scripts/remote_casb.py diff       # 远端 vs 本地 casb-real/ 哈希对比
    python scripts/remote_casb.py pull       # 只把「远端独有」的文件拉回来
    python scripts/remote_casb.py list       # 列出远端 casb 相关目录内容

设计说明：`diff` 是溯源的关键 —— 只存在于本地、实例上没有的文件，
其数字**没有原始采集过程背书**，引用前必须重测。
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

REMOTE_ROOT = "/root/autodl-tmp/casb_real"
LOCAL_ROOT = Path(__file__).resolve().parent.parent / "casb-real"


# ---------------------------------------------------------------- 连接
def _cfg() -> dict:
    missing = [k for k in ("CASB_SSH_HOST", "CASB_SSH_PASSWORD")
               if not os.environ.get(k)]
    if missing:
        raise SystemExit(f"缺少环境变量: {', '.join(missing)}（见模块 docstring）")
    return {
        "hostname": os.environ["CASB_SSH_HOST"],
        "port": int(os.environ.get("CASB_SSH_PORT", "22")),
        "username": os.environ.get("CASB_SSH_USER", "root"),
        "password": os.environ["CASB_SSH_PASSWORD"],
    }


def _client():
    import paramiko
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(timeout=30, **_cfg())
    return c


def _run(c, cmd: str, timeout: int = 180) -> str:
    _, out, _ = c.exec_command(cmd, timeout=timeout)
    return out.read().decode("utf-8", "replace")


# ---------------------------------------------------------------- 命令
def _survey() -> int:
    cmd = r"""
echo '### GPU'; nvidia-smi --query-gpu=name,memory.used,power.draw --format=csv 2>/dev/null || echo 'no GPU / no nvidia-smi'
echo; echo '### 进程'; ps -eo pid,etime,pcpu,cmd --sort=-pcpu 2>/dev/null | head -12
echo; echo '### autodl-tmp'; ls -la /root/autodl-tmp/ 2>/dev/null | head -25
echo; echo '### 磁盘'; df -h /root 2>/dev/null | tail -1
du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh | head -8
echo; echo '### 新于 3 天的结果文件'
find /root -maxdepth 6 -type f -mtime -3 \( -name '*.json' -o -name '*.csv' -o -name '*.log' \) \
  -not -path '*/site-packages/*' -not -path '*/.git/*' 2>/dev/null | head -30
"""
    with _client() as c:
        sys.stdout.write(_run(c, cmd))
    return 0


def _list() -> int:
    cmd = f"""
for d in {REMOTE_ROOT} /root/autodl-tmp/casb /root/autodl-tmp/eval; do
  echo "##### $d"
  [ -d "$d" ] && find "$d" -maxdepth 2 -type f \
    \\( -name '*.json' -o -name '*.csv' -o -name '*.log' -o -name '*.md' \\) \
    -printf '%TY-%Tm-%Td %TH:%TM %10s %p\\n' 2>/dev/null | sort | tail -40
  echo
done
"""
    with _client() as c:
        sys.stdout.write(_run(c, cmd))
    return 0


def _remote_hashes(c) -> dict:
    out = _run(c, f"cd {REMOTE_ROOT} && find . -type f ! -path './dsa_bridge_model/*' "
                  r"! -name '*.pyc' -exec md5sum {} \; 2>/dev/null")
    res = {}
    for line in out.splitlines():
        if not line.strip():
            continue
        h, _, rel = line.partition("  ")
        res[rel.strip().lstrip("./")] = h.strip()
    return res


def _diff() -> int:
    with _client() as c:
        remote = _remote_hashes(c)

    local = {}
    if LOCAL_ROOT.exists():
        for p in LOCAL_ROOT.rglob("*"):
            if p.is_file() and "dsa_bridge_model" not in str(p):
                local[str(p.relative_to(LOCAL_ROOT)).replace("\\", "/")] = \
                    hashlib.md5(p.read_bytes()).hexdigest()

    same = [k for k in remote if k in local and remote[k] == local[k]]
    diff = [k for k in remote if k in local and remote[k] != local[k]]
    only_remote = sorted(k for k in remote if k not in local)
    only_local = sorted(k for k in local if k not in remote)

    print(f"远端 {len(remote)} 个文件 | 本地 {len(local)} 个文件\n")
    print(f"  内容一致            : {len(same)}")
    print(f"  内容不同            : {len(diff)}  {diff}")
    print(f"  仅远端有（可拉回）  : {len(only_remote)}")
    for k in only_remote:
        print(f"      {k}")
    print(f"\n  ❗ 仅本地有（**实例上没有 → 无原始采集背书**）: {len(only_local)}")
    for k in only_local:
        print(f"      {k}")
    if only_local:
        print("\n  → 这些文件的数字引用前必须重测或说明来源。")
    return 0


def _pull() -> int:
    with _client() as c:
        remote = _remote_hashes(c)
    local_names = set()
    if LOCAL_ROOT.exists():
        for p in LOCAL_ROOT.rglob("*"):
            if p.is_file():
                local_names.add(str(p.relative_to(LOCAL_ROOT)).replace("\\", "/"))
    todo = sorted(k for k in remote if k not in local_names)

    if not todo:
        print("远端没有本地缺失的文件，无需拉取。")
        return 0

    import paramiko
    cfg = _cfg()
    t = paramiko.Transport((cfg["hostname"], cfg["port"]))
    t.connect(username=cfg["username"], password=cfg["password"])
    sftp = paramiko.SFTPClient.from_transport(t)
    for rel in todo:
        dst = LOCAL_ROOT / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            sftp.get(f"{REMOTE_ROOT}/{rel}", str(dst))
            print(f"  ✓ {rel}")
        except Exception as e:
            print(f"  ✗ {rel}  {type(e).__name__}: {e}")
    sftp.close()
    t.close()
    print(f"\n拉回 {len(todo)} 个文件 → {LOCAL_ROOT}")
    return 0


CMDS = {"survey": _survey, "list": _list, "diff": _diff, "pull": _pull}


def main() -> int:
    # --- 控制台编码守卫（Windows GBK）---
    # Windows 控制台默认 GBK，而下面的汇总里有 GBK 编不出的字符（✓ ✗ ⚠️ ⇒ − Δ̄ 之类），
    # 直接写 stdout 会抛 UnicodeEncodeError —— **算完了却打不出来**，且只在本地复现
    # （远端是 UTF-8）。见 tests/test_console_encoding.py。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if len(sys.argv) < 2 or sys.argv[1] not in CMDS:
        print(__doc__)
        return 2
    return CMDS[sys.argv[1]]()


if __name__ == "__main__":
    raise SystemExit(main())
