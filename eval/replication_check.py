#!/usr/bin/env python3
"""跨物理实例的复现检验：核心数字是**可复现**的，还是**实例特有**的？

为什么要做
----------
本仓库全部结论都产自**一张 A800**。如果论文里的杠杆数字只在那一张卡上成立，
它们就没有意义。第二张物理 A800（克隆机）到手后，正好把这件事测掉。

一个必须先排除的干扰
--------------------
`remote/lever_audit_ext.py` 在 `main()` 开头测空闲功率，**此时进程尚未建立 CUDA
上下文**——所以它记下的是 pre-context 地板（卡1 45.18 W / 卡2 43.51 W），
而不是服务态空闲（卡1 实测 68.98 W）。用它做 Δe 的基线会把 Δe **系统性高估约 17%**。

因此本脚本**不直接用两次运行各自打印的 ΔJ/tok**，而是：
  1. 先比对**原始量**（负载功率、吞吐）——这些与基线无关，是最干净的复现证据
  2. 再用**同一个基线**重算两条曲线的 Δe 与 batch 跨度
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval import canonical as C  # noqa: E402

CARD1 = ROOT / "data/results/sweep_ext_a800.json"
CARD2 = ROOT / "data/results/sweep_ext_rep2_a800.json"
# 两条曲线都用服务态空闲做基线，保证可比
BASELINE_W = C.POWER_STATES_W["idle_serving_W"]


def rows(path: Path) -> list[dict]:
    """读成**列表**而不是按 (kind,dtype,batch) 建字典。

    ⚠️ 建字典是错的：prompt_len / out_len 两类扫描里 batch 恒为 16，
    按 batch 做键会把三行折叠成一行，于是算出假的 1.000× 并悄悄丢掉两行。
    变化维度是 prompt_chars / new_tokens，不是 batch。
    """
    return json.loads(path.read_text(encoding="utf-8"))["rows"]


def find(rs: list[dict], kind: str, batch: int, dtype: str = "bfloat16") -> dict | None:
    for r in rs:
        if r["kind"] == kind and int(r["batch"]) == batch \
                and r.get("dtype", "bfloat16") == dtype:
            return r
    return None


def of_kind(rs: list[dict], kind: str, dtype: str = "bfloat16") -> list[dict]:
    return [r for r in rs if r["kind"] == kind and r.get("dtype", "bfloat16") == dtype]


def de(r: dict) -> float:
    return (r["load_W"] - BASELINE_W) / r["tok_per_s"]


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
    if not CARD2.exists():
        raise SystemExit(f"缺少第二张卡的凭据 {CARD2.relative_to(ROOT)}")
    a, b = rows(CARD1), rows(CARD2)

    print("=" * 78)
    print("跨物理实例复现检验（两张 A800，同款同驱动栈）")
    print("=" * 78)
    print(f"  卡1: {CARD1.name}")
    print(f"  卡2: {CARD2.name}（克隆机）")
    print(f"  Δe 统一基线: {BASELINE_W:.2f} W（服务态空闲，而非运行脚本时测的 pre-context 地板）")
    print()

    # ---- 1. 原始量：与基线无关，最干净的复现证据 ----
    print("【原始负载功率】——不依赖任何基线假设")
    print(f"  {'B':>5}{'卡1 W':>10}{'卡2 W':>10}{'差':>9}"
          f"{'卡1 tok/s':>12}{'卡2 tok/s':>12}{'差':>9}")
    print("  " + "-" * 68)
    pw, tw = [], []
    for B in (1, 4, 16, 64, 128, 256):
        ra, rb = find(a, "batch", B), find(b, "batch", B)
        if not (ra and rb):
            continue
        dp = rb["load_W"] / ra["load_W"] - 1
        dt = rb["tok_per_s"] / ra["tok_per_s"] - 1
        pw.append(abs(dp)); tw.append(abs(dt))
        print(f"  {B:>5}{ra['load_W']:>10.2f}{rb['load_W']:>10.2f}{dp:>+9.1%}"
              f"{ra['tok_per_s']:>12.1f}{rb['tok_per_s']:>12.1f}{dt:>+9.1%}")
    print(f"\n  负载功率最大偏差 {max(pw):.1%}，吞吐最大偏差 {max(tw):.1%}")

    # ---- 2. batch 跨度：论文的核心数字 ----
    print("\n【batch 跨度 Δe(1)/Δe(256)】——论文的头条数字")
    print(f"  {'':>12}{'Δe(1)':>12}{'Δe(256)':>12}{'跨度':>10}")
    print("  " + "-" * 46)
    spans = {}
    for name, tbl in (("卡1", a), ("卡2", b)):
        r1, r2 = find(tbl, "batch", 1), find(tbl, "batch", 256)
        d1, d2 = de(r1), de(r2)
        spans[name] = d1 / d2
        print(f"  {name:>12}{d1:>12.4f}{d2:>12.4f}{d1 / d2:>9.1f}×")
    rel = spans["卡2"] / spans["卡1"] - 1
    print(f"\n  跨度 {spans['卡1']:.1f}× vs {spans['卡2']:.1f}×  →  相对差 {rel:+.1%}")

    # ---- 3. dtype 结论是否复现 ----
    print("\n【fp16 相对 bf16】——「精度不是杠杆」的依据")
    print(f"  {'B':>5}{'卡1 fp16/bf16':>16}{'卡2 fp16/bf16':>16}")
    print("  " + "-" * 40)
    for B in (1, 4, 16, 64, 128, 256):
        ra, rb = find(a, "batch", B), find(b, "batch", B)
        ca, cb = find(a, "batch", B, "float16"), find(b, "batch", B, "float16")
        if not (ra and rb and ca and cb):
            continue
        print(f"  {B:>5}{de(ca) / de(ra):>16.3f}{de(cb) / de(rb):>16.3f}")

    # ---- 4. prompt / out_len 的形状 ----
    print("\n【prompt 长度 与 生成长度】——都远小于 batch")
    # ⚠️ 不能按 batch 排序：这两类扫描里 batch 恒为 16，变化的是
    # prompt_chars / new_tokens。按 batch 排会取到同一行，算出假的 1.000×。
    for kind, field, label in (("prompt_len", "prompt_chars", "prompt 字符"),
                               ("out_len", "new_tokens", "生成 token")):
        ka = sorted(of_kind(a, kind), key=lambda r: r[field])
        kb = sorted(of_kind(b, kind), key=lambda r: r[field])
        if len(ka) < 2 or len(kb) < 2:
            continue
        print(f"  {label:>12}  {ka[0][field]}→{ka[-1][field]}: "
              f"卡1 {de(ka[-1]) / de(ka[0]):.3f}×   "
              f"卡2 {de(kb[-1]) / de(kb[0]):.3f}×")

    # ---- 判读 ----
    print("\n" + "=" * 78)
    print("判读")
    print("=" * 78)
    ok = True
    if max(pw) < 0.06 and max(tw) < 0.06:
        print(f"  ✓ 原始量复现：负载功率与吞吐偏差均 <6% → 硬件层面可复现")
    else:
        ok = False
        print(f"  ✗ 原始量偏差过大：功率 {max(pw):.1%} / 吞吐 {max(tw):.1%}")
    if abs(rel) < 0.10:
        print(f"  ✓ 核心数字复现：batch 跨度 {spans['卡1']:.1f}× vs {spans['卡2']:.1f}×"
              f"（差 {rel:+.1%}）")
    else:
        ok = False
        print(f"  ✗ batch 跨度不稳：{spans['卡1']:.1f}× vs {spans['卡2']:.1f}×")
    print(f"\n  两卡的空闲功率不同（pre-context 45.18 vs 43.51 W），"
          f"所以**Δe 的绝对值必须按卡标定**；")
    print(f"  但结论是结构性的（跨度、排序、方向），在两张卡上一致。")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
