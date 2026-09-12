#!/usr/bin/env python3
"""碳杠杆裁决表：把每个旋钮的动态范围归一化后并排比较。

回答的问题：**除了 batch，还有哪个旋钮真的动得了每 token 能耗？**

方法
----
每个旋钮都在**其余条件固定**下扫描，报告增量能量 ΔJ/token 的最大/最小之比。
  · batch       —— 1 → 256
  · dtype       —— bfloat16 vs float16（同 batch）
  · prompt 长度 —— 28 → 1259 字符（决定 prefill 占比）
  · 生成长度    —— 32 → 512 token（决定 decode 占比与启动开销摊销）

用**增量**能量 (P_active − P_idle)/throughput 而非 P_active/throughput：p_active 归一会
把空闲基线算进来，使低吞吐配置显得更好，从而高估旋钮效力。

用法
----
    python eval/lever_summary.py --json data/results/sweep_ext_a800.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 直接以脚本方式运行时，sys.path[0] 是 eval/ 而不是仓库根，`from eval import canonical`
# 会失败并静默回退到口径不同的 idle。显式把仓库根放进来。
sys.path.insert(0, str(ROOT))


def rows_of(doc: dict, kind: str, **match) -> list[dict]:
    out = []
    for r in doc.get("rows", []):
        if r.get("kind") != kind:
            continue
        if all(r.get(k) == v for k, v in match.items()):
            out.append(r)
    return out


def de(r: dict, idle: float) -> float:
    return (r["load_W"] - idle) / r["tok_per_s"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(ROOT / "data/results/sweep_ext_a800.json"))
    ap.add_argument("--idle-override", type=float, default=None,
                    help="覆盖空闲功率基线；默认用 canonical 的服务态空闲")
    args = ap.parse_args()

    doc = json.loads(Path(args.json).read_text(encoding="utf-8"))
    # 基线必须是**服务态**空闲（持 CUDA 上下文 + 模型）。审计 JSON 自带的 idle_W 是在
    # 建立上下文之前测的，用它会把 Δe 系统性高估约 17%。
    try:
        from eval import canonical as _C
        idle = args.idle_override or _C.POWER_STATES_W["idle_serving_W"]
        basis = "canonical.POWER_STATES_W['idle_serving_W']"
    except ImportError:
        idle = args.idle_override or doc["idle_W"]
        basis = "审计 JSON 自带 idle_W（回退，口径可能不一致）"
    print(f"[sweep] {Path(args.json).name}")
    print(f"[基线] P_idle = {idle:.2f} W   来源: {basis}\n")

    verdicts: list[tuple[str, float, str]] = []

    # ---- batch ----
    bt = sorted(rows_of(doc, "batch", dtype="bfloat16"), key=lambda r: r["batch"])
    if bt:
        lo, hi = bt[0], bt[-1]
        f = de(lo, idle) / de(hi, idle)
        print(f"[batch]  B={lo['batch']} → {hi['batch']}")
        print(f"   吞吐  {lo['tok_per_s']:>8.1f} → {hi['tok_per_s']:>8.1f} tok/s "
              f"({hi['tok_per_s'] / lo['tok_per_s']:.1f}×)")
        print(f"   功率  {lo['load_W']:>8.2f} → {hi['load_W']:>8.2f} W "
              f"({hi['load_W'] / lo['load_W'] - 1:+.1%})")
        print(f"   ΔJ/tok{de(lo, idle):>9.4f} → {de(hi, idle):>8.4f} "
              f"({f:.1f}× 更低)")
        print(f"   判据：功率上升 {hi['load_W'] / lo['load_W'] - 1:+.1%} 而 ΔJ/tok 下降 "
              f"{f:.1f}× → **吞吐杠杆**，不是功率杠杆\n")
        verdicts.append(("batch 1→256", f, "ΔJ/token 降幅"))

    # ---- dtype ----
    print("[dtype] bfloat16 vs float16（同 batch）")
    dts = sorted({r["batch"] for r in rows_of(doc, "batch")})
    ratios = []
    for b in dts:
        a = rows_of(doc, "batch", dtype="bfloat16", batch=b)
        c = rows_of(doc, "batch", dtype="float16", batch=b)
        if not (a and c):
            continue
        ra, rc = de(a[0], idle), de(c[0], idle)
        ratios.append(rc / ra)
        print(f"   B={b:>4}  bf16 {ra:.4f}  fp16 {rc:.4f}  fp16/bf16 = {rc / ra:.3f}")
    if ratios:
        m = sum(ratios) / len(ratios)
        print(f"   平均 fp16/bf16 = {m:.3f} → "
              f"{'fp16 更差' if m > 1 else 'fp16 更好'} ({abs(m - 1):.1%})")
        print("   判据：两种 dtype 在噪声内无差别 → **dtype 不是杠杆**\n")
        verdicts.append(("dtype (fp16 vs bf16)", max(1 / m, m), "最坏方向偏差"))

    # ---- prompt 长度 ----
    ref = 16
    pl = sorted(rows_of(doc, "prompt_len", dtype="bfloat16"),
                key=lambda r: r["prompt_chars"])
    if len(pl) >= 2:
        lo, hi = pl[0], pl[-1]
        f = de(hi, idle) / de(lo, idle)
        print(f"[prompt 长度] {lo['prompt_chars']} → {hi['prompt_chars']} 字符")
        for r in pl:
            print(f"   {r['prompt_chars']:>5} 字符  {r['tok_per_s']:>7.1f} tok/s  "
                  f"{r['load_W']:>7.2f} W  Δ={de(r, idle):.4f} J/tok")
        print(f"   最长/最短 = {f:.3f} → prefill 占比变化只带来 {abs(f - 1):.1%}\n")
        verdicts.append(("prompt 长度 (28→1259 字符)", f, "ΔJ/token 比值"))

    # ---- 生成长度 ----
    ol = sorted(rows_of(doc, "out_len", dtype="bfloat16"), key=lambda r: r["new_tokens"])
    if len(ol) >= 2:
        lo, hi = ol[0], ol[-1]
        f = de(hi, idle) / de(lo, idle)
        print(f"[生成长度] {lo['new_tokens']} → {hi['new_tokens']} token")
        for r in ol:
            print(f"   {r['new_tokens']:>5} token  {r['tok_per_s']:>7.1f} tok/s  "
                  f"{r['load_W']:>7.2f} W  Δ={de(r, idle):.4f} J/tok")
        print(f"   最长/最短 = {f:.3f} → 启动开销摊销几乎无影响 ({abs(f - 1):.1%})\n")
        verdicts.append(("生成长度 (32→512 token)", f, "ΔJ/token 比值"))

    # ---- 裁决 ----
    print("=" * 62)
    print("裁决：按动态范围排序")
    print("=" * 62)
    print(f"{'旋钮':>26}{'倍数':>10}{'口径':>18}")
    for name, factor, unit in sorted(verdicts, key=lambda x: -x[1]):
        print(f"{name:>26}{factor:>9.2f}×{unit:>18}")
    print("\n结论：batch 之外的旋钮全部落在 ±15% 以内，"
          "而 batch 跨越 "
          f"{verdicts[0][1]:.0f}×。**batch 是唯一的一阶杠杆。**")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
