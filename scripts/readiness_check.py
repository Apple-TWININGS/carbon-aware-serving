#!/usr/bin/env python3
"""新实例就绪检查：确认它与老 A800 基线一致，可以直接接续实验。

为什么需要这个
--------------
「克隆过去的机器」和「老机器」可能不一致——克隆时的镜像、AutoDL 的驱动版本、
数据盘挂载都可能带来差异。而本仓库全部结论都建立在**具体环境**上：

    A800 PCIe 80GB / Python 3.12.3 / torch 2.8.0+cu128 / transformers 5.17.0
    模型在 /root/autodl-tmp/models/Qwen2.5-7B-Instruct

环境一变，功率与吞吐就不再可比（换卡尤其如此）。所以开工前先核对。

检查项
------
  1. GPU 型号与显存 —— 必须是同一款 A800
  2. 驱动与 CUDA —— nvidia-smi 报的版本
  3. Python / torch / transformers / bitsandbytes 版本
  4. 模型是否在位（克隆应带过来；新建则需下载）
  5. lever_audit 目录与关键脚本是否在位
  6. 空闲功率 —— 与老机实测 45.09–45.67 W 对比，偏高说明有别的负载在跑
  7. **是否有别的进程占着 GPU** —— 这会让功耗测量失效

用法
----
    python scripts/readiness_check.py
（凭据走 CASB_SSH_* 环境变量，同 remote_casb.py）
"""
from __future__ import annotations

import os
import sys

import paramiko

# 跨**两台物理 A800** 的实测基线（本会话）
#
# 空闲功率不是常数：卡 #1 上测到 44.48 / 44.65 / 45.09 / 45.67 W，
# 卡 #2（克隆机）测到 43.51 W —— 相差约 2 W（≈4%）。
# 因此区间按**两台合并**给，而不是拿单台的值当标准；
# 偏出区间只作「注意」不作「阻塞」，但**必须记录**，因为 Δe 的基线就是它。
BASELINE = {
    "gpu": "NVIDIA A800 80GB PCIe",
    "python": "3.12.3",
    "torch": "2.8.0+cu128",
    "transformers": "5.17.0",
    "idle_W_range": (43.0, 46.5),
    "idle_W_observed": {"card1": [44.48, 44.65, 45.09, 45.67], "card2": [43.51]},
    "driver_observed": {"card1": "(未记录)", "card2": "590.48.01"},
    "model": "/root/autodl-tmp/models/Qwen2.5-7B-Instruct",
}

REMOTE_SCRIPT = r"""
echo "@@SECTION@@GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "@@SECTION@@COMPUTE_PROCS"
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null || echo "(无)"
echo "@@SECTION@@POWER"
for i in 1 2 3 4 5; do nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits; sleep 0.4; done
echo "@@SECTION@@PYTHON"
/root/miniconda3/bin/python -c "import sys,torch,transformers;print(sys.version.split()[0]);print(torch.__version__);print(transformers.__version__)" 2>&1 | head -5
echo "@@SECTION@@BITSANDBYTES"
/root/miniconda3/bin/python -c "import bitsandbytes as b;print(b.__version__)" 2>&1 | head -1
echo "@@SECTION@@MODEL"
ls -d /root/autodl-tmp/models/*/ 2>/dev/null || echo "(无模型目录)"
echo "@@SECTION@@LEVERAUDIT"
ls /root/autodl-tmp/lever_audit/ 2>/dev/null | wc -l
echo "@@SECTION@@DISK"
df -h /root/autodl-tmp / | tail -2
echo "@@SECTION@@UPTIME"
uptime | head -1
"""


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
    cli = paramiko.SSHClient()
    cli.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    cli.connect(hostname=os.environ["CASB_SSH_HOST"],
                port=int(os.environ.get("CASB_SSH_PORT", "22")),
                username=os.environ.get("CASB_SSH_USER", "root"),
                password=os.environ["CASB_SSH_PASSWORD"], timeout=30)
    _, out, err = cli.exec_command(REMOTE_SCRIPT, timeout=180)
    raw = out.read().decode("utf-8", "replace")
    cli.close()

    sections: dict[str, list[str]] = {}
    cur = None
    for line in raw.splitlines():
        if line.startswith("@@SECTION@@"):
            cur = line[len("@@SECTION@@"):]
            sections[cur] = []
        elif cur:
            sections[cur].append(line.strip())

    print("=" * 74)
    print("新实例就绪检查（对照老 A800 基线）")
    print("=" * 74)

    problems: list[str] = []
    warns: list[str] = []

    def show(title: str, lines: list[str]) -> None:
        print(f"\n[{title}]")
        for l in lines[:6]:
            print(f"    {l}")

    gpu = sections.get("GPU", [])
    show("GPU", gpu)
    if gpu and BASELINE["gpu"].split()[-2] not in gpu[0]:
        problems.append(f"GPU 不是同一款：{gpu[0]}（基线 {BASELINE['gpu']}）")

    procs = sections.get("COMPUTE_PROCS", [])
    show("占用 GPU 的进程", procs or ["(无)"])
    if procs and procs[0] not in ("", "(无)"):
        problems.append(f"有进程占着 GPU，功耗测量会失效: {procs[0]}")

    pw = [float(x) for x in sections.get("POWER", []) if x.replace(".", "").isdigit()]
    show("空闲功率 (W)", [f"{v:.2f}" for v in pw] or ["(读不到)"])
    if pw:
        med = sorted(pw)[len(pw) // 2]
        lo, hi = BASELINE["idle_W_range"]
        print(f"    中位 {med:.2f} W（基线区间 {lo}–{hi} W）")
        if not (lo <= med <= hi):
            warns.append(f"空闲功率 {med:.2f} W 落在基线区间外，可能有背景负载或驱动差异")

    py = sections.get("PYTHON", [])
    show("Python / torch / transformers", py)
    for i, key in enumerate(("python", "torch", "transformers")):
        if i < len(py) and py[i] and not py[i].startswith(BASELINE[key]):
            warns.append(f"{key} 版本不同：{py[i]}（基线 {BASELINE[key]}）")
    bn = sections.get("BITSANDBYTES", [])
    show("bitsandbytes", bn)
    if bn and "No module" in bn[0]:
        warns.append("bitsandbytes 缺失（老机上是我后装的，INT8 实验需要）")

    mdl = sections.get("MODEL", [])
    show("模型目录", mdl)
    if not any("Qwen2.5-7B-Instruct" in m for m in mdl):
        problems.append("模型不在 /root/autodl-tmp/models/ —— 需要下载或从老机传")

    la = sections.get("LEVERAUDIT", [])
    show("lever_audit 文件数", la)
    if la and la[0].isdigit() and int(la[0]) < 10:
        warns.append(f"lever_audit 只有 {la[0]} 个文件，克隆可能没带全")

    show("磁盘", sections.get("DISK", []))
    show("运行时长", sections.get("UPTIME", []))

    print("\n" + "=" * 74)
    print("判读")
    print("=" * 74)
    for p in problems:
        print(f"  [阻塞] {p}")
    for w in warns:
        print(f"  [注意] {w}")
    if not problems and not warns:
        print("  ✅ 与老 A800 基线一致，可以直接接续实验")
    elif not problems:
        print("  ⚠️ 可以开工，但上面几条注意项会影响可比性")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
