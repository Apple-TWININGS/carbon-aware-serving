"""取回老实例上最后一批尚未入库的文件。

背景：那台 A800 的 GPU 已被回收（`nvidia-smi` 空），只剩数据盘可读。
本脚本把「还在实例上、但本地没有」的文件捞干净，然后那份实例就可以放弃了。

对比依据：本地已有 13 个 `data/results/*_a800.json` 原始凭据，
缺的是扫描的**逐配置**中间文件、探针验证跑、以及 LaTeX 的**编译日志**。

凭据走环境变量（同 remote_casb.py / remote_run.py）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import paramiko

CASB = Path(r"D:\my_projects\carbon-aware-serving")
LUMYN = Path(r"D:\my_projects\lumyn_v14")

# (远端路径, 本地路径) —— 全部是「本地尚无」的
FILES: list[tuple[str, Path]] = [
    # CASB：逐配置的截止期扫描结果（聚合结果已在库）
    ("/root/autodl-tmp/lever_audit/sweep/duty.json", CASB / "data/results/sweep_duty.json"),
    ("/root/autodl-tmp/lever_audit/sweep/stz_d0.5.json", CASB / "data/results/sweep_stz_d0.5.json"),
    ("/root/autodl-tmp/lever_audit/sweep/stz_d1.json", CASB / "data/results/sweep_stz_d1.json"),
    ("/root/autodl-tmp/lever_audit/sweep/stz_d2.json", CASB / "data/results/sweep_stz_d2.json"),
    ("/root/autodl-tmp/lever_audit/sweep/stz_d4.json", CASB / "data/results/sweep_stz_d4.json"),
    ("/root/autodl-tmp/lever_audit/sweep/stz_d6.json", CASB / "data/results/sweep_stz_d6.json"),
    # CASB：其余尚未入库的中间产物
    ("/root/autodl-tmp/lever_audit/instance_coldstart_before.json",
     CASB / "data/results/instance_coldstart_probe_a800.json"),
    ("/root/autodl-tmp/lever_audit/batch_scan.json",
     CASB / "data/results/batch_scan_a800.json"),
    ("/root/autodl-tmp/lever_audit/closed_loop_duty.json",
     CASB / "data/results/closed_loop_duty_degenerate_a800.json"),
    # Lumyn：LaTeX 编译日志 —— README 里「10 页 / 0 未定义引用 / 0 Overfull」
    # 的原始证据，之前只取了 PDF 没取日志
    ("/root/autodl-tmp/lumyn_paper/main.log", LUMYN / "lumyn/docs/paper/build.log"),
]


def main() -> int:
    t = paramiko.Transport((os.environ["CASB_SSH_HOST"],
                            int(os.environ.get("CASB_SSH_PORT", "22"))))
    t.connect(username=os.environ.get("CASB_SSH_USER", "root"),
              password=os.environ["CASB_SSH_PASSWORD"])
    sftp = paramiko.SFTPClient.from_transport(t)
    ok = miss = 0
    total = 0
    for rem, dst in FILES:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        try:
            sftp.get(rem, str(tmp))
            tmp.replace(dst)
            n = dst.stat().st_size
            total += n
            ok += 1
            print(f"[get]  {Path(rem).name:<34} -> {dst.name}  ({n} B)")
        except IOError as e:
            miss += 1
            print(f"[miss] {rem}: {e}")
            if tmp.exists():
                tmp.unlink()
    sftp.close()
    t.close()
    print(f"\n取回 {ok} 个，缺失 {miss} 个，合计 {total / 1024:.1f} KB")
    return 0 if miss == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
