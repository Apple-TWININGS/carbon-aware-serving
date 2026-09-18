#!/usr/bin/env python3
"""Amdahl 闸：注意力在**端到端**里占多少？——决定"要不要做稀疏化"的查表实验。

为什么这个实验排在所有优化之前
------------------------------
实测已经给出两个端点：
  · batch=1 解码一步（ctx=2048）：注意力 1.3 ms / 整步 22 ms ≈ **6%** ⇒ 稀疏化最多省 6%
  · 邻库 DSA-HMMP 的当前口径（其主 README §6.9）：真 fp16 DiT 上自研稀疏 kernel
    **比 FlashAttention 慢 1.82×**（4.69 vs 2.57 ms），端到端 DiT 生成固定带 **1.23×**、
    自适应 **2.80×** 地**更慢**；等 FLOPs 预算下**整头跳过比稀疏带少损失 10–50× 保真**。

  ⚠️ 本文件**此前**引用的是该库 `TRITON_RESULTS.md` 的 "kernel 12.89× → 端到端 1.04×"。
  那族数字已被该库自己废弃（"must not be cited as a performance result"：
  window=4 使加速比 ≈ N/window 成为模式的定义而非 kernel 的成绩，且那批运行
  cos 保真仅 0.32–0.46，即算的不是同一个东西）。**已撤换。**
  纪律：引用外部数字前核对对方**当前**的 README，不能只读它的 docs/。

但这两点都不足以决定"哪里值得投入"，因为占比随 **n²** 上升。本脚本把占比测成一张表：
**prefill 阶段**（compute-bound）在不同上下文长度与 batch 下的注意力份额。

判据（写死，避免事后解释）
--------------------------
  · 份额 < 10%  ⇒ **不做**任何注意力稀疏化（天花板太低，任何记账开销都会吃掉它）
  · 份额 10–30% ⇒ 只有"零记账开销"的实现才可能正收益，必须先证明 mask 成本 ≈ 0
  · 份额 > 30%  ⇒ 稀疏/线性注意力才值得作为一等手段
测量方法：给每个 attention 模块挂 pre/post hook，用 CUDA events 记它自己的墙钟时间；
总时间用同一段前向的 events。占比 = Σ注意力时间 / 总时间。

用法
----
    python remote/probe_attention_share.py --dry-run
    python remote/probe_attention_share.py --out /root/autodl-tmp/lever_audit/attention_share.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILLER = ("Rayleigh scattering makes the sky blue because air molecules scatter short "
          "wavelengths far more strongly than long ones. ")


def plan(cases, iters: int) -> None:
    print("=" * 92)
    print("Amdahl 闸：prefill 阶段的注意力份额（决定要不要做稀疏化）")
    print("=" * 92)
    print(f"  用例 (batch, ctx)：{cases}")
    print(f"  每个用例重复 {iters} 次取中位；CUDA events 计时")
    print()
    print("  测两件事，同一次前向：")
    print("    · 总时间（整模型 prefill 前向）")
    print("    · Σ 注意力模块时间（每个 self_attn 挂 pre/post hook）")
    print("  占比 = Σ注意力 / 总时间")
    print()
    print("  判据：<10% 不做；10–30% 仅当 mask 开销≈0 才做；>30% 才值得当一等手段。")
    print("  不测什么：不改产物；不测质量；只回答「份额多少」。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="注意力端到端份额（Amdahl 闸）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/attention_share.json")
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 4096, 16384])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases = [(b, c) for b in args.batch for c in args.ctx]
    if args.dry_run:
        plan(cases, args.iters)
        print("\n[dry-run] 未加载模型、未计时、未写产物。")
        return 0

    import torch                                            # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    model.eval()

    # 给每个 attention 模块计时：pre-hook 记开始 event，post-hook 记结束 event
    spans: list[tuple] = []
    current: dict[int, object] = {}

    def pre(mod, inp, idx=None):
        s = torch.cuda.Event(enable_timing=True)
        s.record()
        current[id(mod)] = s

    def post(mod, inp, out, idx=None):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        s = current.pop(id(mod), None)
        if s is not None:
            spans.append((s, e))

    for mod in model.modules():
        if mod.__class__.__name__.endswith("Attention"):
            mod.register_forward_pre_hook(pre)
            mod.register_forward_hook(post)

    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < max(args.ctx):
        text += FILLER
    ids_all = tok(text, add_special_tokens=False)["input_ids"]

    rows = []
    print(f"\n{'batch':>6}{'ctx':>7}{'总 ms':>10}{'注意力 ms':>12}{'份额':>9}   判据")
    for batch, ctx in cases:
        ids = torch.tensor([ids_all[:ctx]] * batch, device="cuda:0")
        for _ in range(3):                                   # 预热
            with torch.no_grad():
                model(ids, use_cache=False)
        totals, attns = [], []
        for _ in range(args.iters):
            spans.clear()
            torch.cuda.synchronize()
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record()
            with torch.no_grad():
                model(ids, use_cache=False)
            e.record(); torch.cuda.synchronize()
            totals.append(s.elapsed_time(e))
            attns.append(sum(a.elapsed_time(b) for a, b in spans))
        tot, att = statistics.median(totals), statistics.median(attns)
        share = att / tot if tot else float("nan")
        verdict = ("**不做**（天花板 <10%）" if share < 0.10 else
                   "仅当 mask 开销≈0 才做（10–30%）" if share < 0.30 else
                   "**值得当一等手段**（>30%）")
        rows.append({"batch": batch, "ctx": ctx, "total_ms": tot,
                     "attn_ms": att, "attn_share": share, "verdict": verdict})
        print(f"{batch:>6}{ctx:>7}{tot:>10.2f}{att:>12.2f}{share:>8.1%}   {verdict}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "attention_share/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "ctx": args.ctx, "batch": args.batch, "iters": args.iters,
        "purpose": "把「要不要做注意力稀疏化」变成查表：份额 <10% 一律不做",
        "does_not_measure": ["质量", "功率", "解码阶段（那是另一端，实测 ~6%）"],
        "criterion": {"below_10pct": "不做", "10_to_30pct": "仅当 mask 开销≈0",
                      "above_30pct": "值得当一等手段"},
        "rows": rows,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
