"""给 main.tex 里所有 table 环境统一加 \\small，修复表格溢出。

为什么不逐表用 \\resizebox{\\textwidth}{!}{...}
------------------------------------------------
resizebox 会按各表自身的宽度算出不同的缩放系数，导致**每张表字号都不一样**，
排版上很难看。统一 \\small 只降一级字号，所有表保持一致。

本脚本幂等：已加过的不会重复加。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

P = Path(r"D:\my_projects\lumyn_v14\lumyn\docs\paper\main.tex")
MARK = "% [fit] table font reduced to \\small; see build note in preamble"


def main() -> int:
    src = P.read_text(encoding="utf-8")
    lines = src.splitlines()
    out: list[str] = []
    n_tables = n_added = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        out.append(line)
        if re.match(r"\\begin\{table\}", line.strip()):
            n_tables += 1
            # 找该环境内的 \centering，在它后面插 \small
            j = i + 1
            while j < len(lines) and r"\end{table}" not in lines[j]:
                out.append(lines[j])
                if lines[j].strip() == r"\centering":
                    # 看下一行是不是已经加过
                    nxt = lines[j + 1].strip() if j + 1 < len(lines) else ""
                    if nxt != r"\small":
                        out.append(r"\small")
                        out.append(MARK)
                        n_added += 1
                j += 1
            i = j
            continue
        i += 1

    new = "\n".join(out) + ("\n" if src.endswith("\n") else "")
    P.write_text(new, encoding="utf-8")
    print(f"table 环境总数: {n_tables}")
    print(f"新加 \\small 的数量: {n_added}")
    print(f"行数: {len(lines)} -> {len(new.splitlines())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
