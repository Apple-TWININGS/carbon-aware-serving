#!/usr/bin/env python3
"""找出可用的 Python 解释器与依赖（只读）。"""
from __future__ import annotations

import os
import sys

import paramiko

CMD = r"""
echo '########## 候选解释器 ##########'
for p in /root/miniconda3/bin/python /root/miniconda3/envs/*/bin/python \
         /usr/bin/python3 /usr/local/bin/python3; do
  [ -x "$p" ] && echo "  $p  ->  $($p -V 2>&1)"
done

PY=$(ls /root/miniconda3/bin/python 2>/dev/null || which python3)
echo
echo "使用: $PY"

echo
echo '########## 依赖版本 ##########'
$PY - <<'PYEOF'
mods = ["torch","transformers","vllm","bitsandbytes","accelerate","datasets",
        "flash_attn","triton","psutil","pynvml"]
import importlib
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:<14} {getattr(mod,'__version__','?')}")
    except Exception:
        print(f"  {m:<14} -")
import torch
print()
print(f"  cuda available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"  device         : {torch.cuda.get_device_name(0)}")
    print(f"  capability     : {torch.cuda.get_device_capability(0)}")
    print(f"  bf16 supported : {torch.cuda.is_bf16_supported()}")
PYEOF

echo
echo '########## 模型目录 ##########'
ls -la /root/autodl-tmp/models/ 2>/dev/null | head -20
echo '--- HF cache 中的模型 ---'
find /root/.cache/huggingface/hub -maxdepth 1 -name 'models--*' 2>/dev/null | sed 's#.*models--##' | head -20

echo
echo '########## nvidia-smi 可用性 ##########'
which nvidia-smi && nvidia-smi --query-gpu=power.draw --format=csv,noheader -lms 100 -c 3 2>/dev/null
"""


def main() -> int:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(hostname=os.environ["CASB_SSH_HOST"],
              port=int(os.environ.get("CASB_SSH_PORT", "22")),
              username=os.environ.get("CASB_SSH_USER", "root"),
              password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    _, out, err = c.exec_command(CMD, timeout=240)
    sys.stdout.write(out.read().decode("utf-8", "replace"))
    e = err.read().decode("utf-8", "replace").strip()
    if e:
        print(f"\n[stderr]\n{e[:1500]}")
    c.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
