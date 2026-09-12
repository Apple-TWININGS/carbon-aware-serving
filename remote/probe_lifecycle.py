#!/usr/bin/env python3
"""只读探测实例的电源/生命周期能力，判断 σ→1 在真实云上能做到哪一步。

**本脚本不做任何破坏性操作**：不 suspend、不 reboot、不写 /sys/power/*。
只读取内核与容器暴露的能力位，用于判断「实例级冷启动」这条路的可行边界。

探测项
------
  · 虚拟化类型（裸机 / KVM / 容器）—— 决定 /sys/power 是否属于我们
  · /sys/power/state 的**可写性**（只 stat，不写）
  · cgroup 与 PID namespace 是否隔离 —— 容器里 suspend 会挂掉宿主机
  · GPU 的持久模式与可否 power-off（nvidia-smi 只读查询）
  · 从 dmesg / 容器启动记录能拿到的「实例启动耗时」下界
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

CMDS: list[tuple[str, str]] = [
    ("虚拟化类型", "systemd-detect-virt 2>&1 || echo '(no systemd-detect-virt)'"),
    ("内核", "uname -a"),
    ("是否容器", "cat /proc/1/cgroup 2>&1 | head -3"),
    ("PID 1", "ps -p 1 -o comm= 2>&1; readlink /proc/1/ns/pid 2>&1; readlink /proc/self/ns/pid 2>&1"),
    ("电源状态", "cat /sys/power/state 2>&1"),
    ("电源状态权限", "ls -l /sys/power/state 2>&1; test -w /sys/power/state && echo WRITABLE || echo 'NOT-WRITABLE'"),
    ("挂起支持", "cat /sys/power/mem_sleep 2>&1 || echo '(无 mem_sleep)'"),
    ("磁盘挂起", "cat /sys/power/disk 2>&1 || echo '(无 disk)'"),
    ("resume 记录", "cat /sys/power/resume 2>&1 | head -c 60; echo"),
    ("dmesg 可用", "dmesg 2>&1 | tail -2 || echo '(dmesg 受限)'"),
    ("启动耗时线索", "cat /proc/uptime"),
    ("GPU 持久模式", "nvidia-smi --query-gpu=persistence_mode,power.draw,power.limit,power.min_limit,power.max_limit --format=csv 2>&1"),
    ("GPU 可重置性", "nvidia-smi --query-gpu=compute_mode,mig.mode.current,serial --format=csv 2>&1"),
    ("nvidia-smi 子命令", "nvidia-smi --help 2>&1 | grep -iE 'reset|power|gpu-reset' | head -8"),
    ("主机内存", "free -g | head -2"),
    ("块设备", "lsblk -d -o NAME,SIZE,ROTA,MODEL 2>&1 | head -8"),
    ("模型所在盘", "df -h /root/autodl-tmp | tail -1"),
]

# 只读判定：这些路径即使可写也不碰
READONLY_ONLY = ("/sys/power/", "reboot", "shutdown", "systemctl")


def run(cmd: str, timeout: int = 20) -> str:
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        return out or "(无输出)"
    except Exception as e:  # noqa: BLE001
        return f"(失败: {type(e).__name__}: {e})"


def main() -> int:
    print("=" * 78)
    print("实例电源/生命周期能力探测（**只读**，不做任何破坏性操作）")
    print("=" * 78)
    results: dict[str, str] = {}
    for label, cmd in CMDS:
        out = run(cmd)
        results[label] = out
        print(f"\n[{label}]")
        for line in out.splitlines()[:6]:
            print(f"    {line}")

    print("\n" + "=" * 78)
    print("判读")
    print("=" * 78)
    virt = results.get("虚拟化类型", "")
    container = "docker" in results.get("PID 1", "").lower() or \
                "docker" in results.get("是否容器", "").lower()
    writable = "WRITABLE" in results.get("电源状态权限", "")
    has_mem = "mem" in results.get("电源状态", "")

    print(f"  虚拟化: {virt.splitlines()[0] if virt else '?'}")
    print(f"  容器隔离: {'是' if container else '否/不明'}")
    print(f"  /sys/power/state 可写: {'是' if writable else '否'}")
    print(f"  内核声明支持 mem 挂起: {'是' if has_mem else '否'}")
    print()
    if not writable:
        print("  → 内核**声明**支持挂起，但当前命名空间不可写：")
        print("    这是共享内核的容器，suspend 会作用于**宿主机**，")
        print("    因此不能在实例内部安全地做 —— σ→1 只能走「整实例回收」，")
        print("    那需要云控制台/API，无法从容器内测量。")
    else:
        print("  → /sys/power/state 可写。但**本脚本不会去写**：")
        print("    在共享内核上 suspend 可能挂起宿主机，或让本会话永久失联。")
        print("    该操作需要用户明确授权，且应在能重启实例的前提下进行。")

    out = Path("/root/autodl-tmp/lever_audit/capability_probe.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"\n[write] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
