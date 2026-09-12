#!/usr/bin/env python3
"""对新实例做只读盘点：GPU / 环境 / 模型 / 磁盘。

凭据走环境变量：
    CASB_SSH_HOST, CASB_SSH_PORT, CASB_SSH_USER, CASB_SSH_PASSWORD
"""
from __future__ import annotations

import os
import sys

import paramiko

CMD = r"""
echo '########## 1. GPU ##########'
nvidia-smi --query-gpu=index,name,memory.total,memory.used,power.draw,power.limit,utilization.gpu --format=csv 2>/dev/null || echo 'NO GPU'
echo
nvidia-smi -q -d POWER 2>/dev/null | head -30

echo
echo '########## 2. 主机 ##########'
hostname; nproc; free -g | head -2; df -h /root | tail -1

echo
echo '########## 3. Python / 框架 ##########'
python -V 2>&1
python - <<'PY' 2>/dev/null
mods = ["torch","transformers","vllm","bitsandbytes","datasets","accelerate","auto_gptq","awq","triton"]
for m in mods:
    try:
        mod = __import__(m)
        print(f"  {m:<14} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"  {m:<14} -")
PY

echo
echo '########## 4. 已缓存模型 ##########'
ls -d /root/.cache/huggingface/hub/models--* 2>/dev/null | sed 's#.*models--##' | head -20
echo '--- autodl-tmp 下的模型目录 ---'
ls -d /root/autodl-tmp/*/ 2>/dev/null | head -20

echo
echo '########## 5. autodl-tmp ##########'
ls -la /root/autodl-tmp/ 2>/dev/null | head -25
du -sh /root/autodl-tmp/* 2>/dev/null | sort -rh | head -8

echo
echo '########## 6. 有无现成工作区 ##########'
find /root -maxdepth 3 -type d \( -name '*casb*' -o -name '*lever*' -o -name '*bench*' \) 2>/dev/null | head
"""


def main() -> int:
    missing = [k for k in ("CASB_SSH_HOST", "CASB_SSH_PASSWORD") if not os.environ.get(k)]
    if missing:
        print(f"缺少环境变量: {', '.join(missing)}")
        return 2
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=os.environ["CASB_SSH_HOST"],
              port=int(os.environ.get("CASB_SSH_PORT", "22")),
              username=os.environ.get("CASB_SSH_USER", "root"),
              password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    _, out, err = c.exec_command(CMD, timeout=180)
    sys.stdout.write(out.read().decode("utf-8", "replace"))
    e = err.read().decode("utf-8", "replace").strip()
    if e:
        print(f"\n[stderr]\n{e[:1500]}")
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
