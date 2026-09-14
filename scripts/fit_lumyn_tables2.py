"""把仍溢出的那几张表从 \\small 再降到 \\footnotesize。

只降这几张最宽的表——它们是全篇最宽的，行内字号低一级是排版上的常规做法，
不影响其余 11 张表的一致性。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

P = Path(r"D:\my_projects\lumyn_v14\lumyn\docs\paper\main.tex")
# main.tex 里报出的剩余溢出所在行段（1-based，来自 main.log）
OVERFULL = [(356, 367), (375, 386), (533, 545)]


def main() -> int:
    lines = P.read_text(encoding="utf-8").splitlines()
    # 建表环境区间
    envs: list[tuple[int, int]] = []
    start = None
    for i, l in enumerate(lines):
        if re.match(r"\\begin\{table\}", l.strip()):
            start = i
        elif l.strip().startswith(r"\end{table}") and start is not None:
            envs.append((start, i))
            start = None

    print(f"table 环境数: {len(envs)}")
    targets = []
    for env in envs:
        lo, hi = env[0] + 1, env[1] + 1          # 转 1-based
        for a, b in OVERFULL:
            if not (hi < a or lo > b):
                targets.append(env)
                break
    print(f"命中的表: {[(a + 1, b + 1) for a, b in targets]}")

    n = 0
    for a, _ in targets:
        for j in range(a, min(a + 8, len(lines))):
            if lines[j].strip() == r"\small":
                lines[j] = lines[j].replace(r"\small", r"\footnotesize")
                # 紧跟的注释也更新
                if j + 1 < len(lines) and "[fit]" in lines[j + 1]:
                    lines[j + 1] = "% [fit] \\footnotesize: this table is the widest in the paper"
                n += 1
                break
    P.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"改为 \\footnotesize 的表数: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
