#!/usr/bin/env python3
"""把 bridge 的吞吐惩罚**归因到实现**：同一个稀疏 mask，四种落地方式的耗时。

为什么要这个实验
----------------
`measure_bridge_vs_full.py` 测出 bridge 的 E/N 比 full 高 21–31%（n=5，可分辨）。
但那只是**现象**。论文要改，就得回答「这 31% 是稀疏这件事的代价，还是这版实现的代价？」

代码里有两条可疑路径，都能单独解释几十个百分点：

1. `casb/bridging/dsa_interface._sasa_mask` 构造的是**加法 float mask**
   （`mask = zeros(Nq, Nk, dtype=float16)`；屏蔽位填 `-inf`；再 `.expand(B,H,Nq,Nk).contiguous()`）。
   **给 SDPA 传稠密加法 mask 会让 PyTorch 退回非融合后端**（flash 要求无 mask 或纯因果），
   于是 score 矩阵要物化、softmax 也失去融合。
2. `casb/bridging/dsa_blocks.block_sparse_attention` 是 **Python 双层 for 循环**逐块调用，
   内层每次 `torch.tensor(-65504.0, ...)` 现造张量；解码时 Nq=1、Nk=2048、block=64
   ⇒ 每层 32 次内层迭代 × 28 层 = 896 次「几十微秒级」的 kernel 启动。

所以本实验固定**同一个 mask**，只换落地方式：

    plain        —— 不带 mask 的原生 SDPA（融合后端）
    bool_mask    —— 传**布尔** mask 给 SDPA（PyTorch 2.x 仍可用高效后端）
    float_mask   —— 传加法 0/-inf float mask（= dsa_interface 现在的做法）
    block_loop   —— 走 dsa_blocks.block_sparse_attention（Python 逐块循环）

判读
----
- 若 `block_loop` 远慢于 `float_mask`：惩罚主要在**逐块 Python 循环**，换真 Triton kernel 可解。
- 若 `float_mask` 远慢于 `plain` 而 `bool_mask` ≈ `plain`：惩罚主要在**加法 mask 关掉了融合**，
  改一行（bool mask）就能拿回来——这是**实现 bug 级**的结论，会让论文的措辞从
  「稀疏不可行」变成「这一版稀疏实现的 mask 落地方式不可行」。
- 若四者都接近：那惩罚另有来源（例如 GQA 展开或 mask 构造的 O(N²)），继续查。

用法
----
    python remote/probe_bridge_overhead.py --dry-run
    python remote/probe_bridge_overhead.py --out /root/autodl-tmp/lever_audit/bridge_overhead.json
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

#: 与 Qwen2.5-7B 一致的形状：28 个 query head、4 个 KV head（GQA）、head_dim 128
N_HEADS, N_KV_HEADS, HEAD_DIM = 28, 4, 128
WINDOW, REMOTE_BLOCKS, BLOCK = 16, 2, 64


def plan(cases: list[tuple[int, int]], iters: int) -> None:
    print("=" * 92)
    print("bridge 惩罚归因：同一 mask、四种落地方式（只测注意力层）")
    print("=" * 92)
    print(f"  形状：heads={N_HEADS}, kv_heads={N_KV_HEADS}(GQA), dim={HEAD_DIM}, fp16, A800")
    print(f"  用例 (Nq, Nk)：{cases}   —— Nq=1 是解码一步，Nq=Nk 是 prefill")
    print(f"  每次用例重复 {iters} 次取中位；CUDA events 计时")
    print()
    print("  变体：")
    print("    plain      原生 SDPA（无 mask，融合后端）")
    print("    bool_mask  布尔 mask（同一条稀疏 mask，但走 bool 路径）")
    print("    float_mask 加法 0/-inf float mask ← dsa_interface 现在的做法")
    print("    block_loop dsa_blocks.block_sparse_attention（Python 逐块循环）")
    print()
    print("  不测什么：不改任何既有产物；不加载模型；只回答「开销在哪一环」。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="注意力层隔离实验：mask 落地方式的耗时")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/bridge_overhead.json")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--cases", type=int, nargs="+", default=[1, 2048, 8192],
                    help="Nk 取值；Nq=1（解码）与 Nq=Nk（prefill）都会跑")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases: list[tuple[int, int]] = []
    for nk in args.cases:
        cases.append((1, nk))
        if nk > 1:
            cases.append((nk, nk))

    if args.dry_run:
        plan(cases, args.iters)
        print("\n[dry-run] 未加载 GPU、未计时、未写产物。")
        return 0

    import torch                                    # noqa: PLC0415
    import torch.nn.functional as F                 # noqa: PLC0415
    from casb.bridging.dsa_blocks import block_sparse_attention   # noqa: PLC0415
    from casb.bridging.dsa_interface import _sasa_bool            # noqa: PLC0415

    dev, dt = "cuda:0", torch.float16
    torch.manual_seed(0)
    g = torch.Generator(device=dev).manual_seed(0)

    def mk(nq: int, nk: int):
        q = torch.randn(1, N_HEADS, nq, HEAD_DIM, device=dev, dtype=dt, generator=g)
        k = torch.randn(1, N_KV_HEADS, nk, HEAD_DIM, device=dev, dtype=dt, generator=g)
        v = torch.randn(1, N_KV_HEADS, nk, HEAD_DIM, device=dev, dtype=dt, generator=g)
        # GQA：把 KV 展成 query head 数（与 transformers 的 repeat_kv 同义）
        rep = N_HEADS // N_KV_HEADS
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        return q, k, v

    def timeit(fn, iters: int) -> float:
        for _ in range(5):                     # 预热
            fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
            s.record(); fn(); e.record(); torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        return statistics.median(ts)           # ms

    rows: list[dict] = []
    print(f"\n{'Nq':>6}{'Nk':>7}" + "".join(f"{v:>13}" for v in
                                            ("plain", "bool_mask", "float_mask", "block_loop")))
    for nq, nk in cases:
        q, k, v = mk(nq, nk)
        keep = _sasa_bool(nq, nk, WINDOW, REMOTE_BLOCKS, q.device)          # (nq, nk) bool
        bm = keep[None, None].expand(1, N_HEADS, nq, nk).contiguous()
        fm = torch.zeros(1, N_HEADS, nq, nk, device=dev, dtype=dt)
        fm = fm.masked_fill(~bm, float("-inf")).contiguous()

        variants = {
            "plain": lambda: F.scaled_dot_product_attention(q, k, v),
            "bool_mask": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=bm),
            "float_mask": lambda: F.scaled_dot_product_attention(q, k, v, attn_mask=fm),
            "block_loop": lambda: block_sparse_attention(q, k, v, keep, block_size=BLOCK),
        }
        ms = {name: timeit(fn, args.iters) for name, fn in variants.items()}
        rows.append({"nq": nq, "nk": nk, "ms": ms,
                     "kept_frac": float(keep.float().mean())})
        base = ms["plain"]
        print(f"{nq:>6}{nk:>7}" + "".join(f"{ms[v]:>13.3f}" for v in variants))
        print(f"{'':>6}{'倍率':>7}" + "".join(f"{ms[v] / base:>12.2f}x" for v in variants))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "bridge_overhead/1",
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "shape": {"heads": N_HEADS, "kv_heads": N_KV_HEADS, "dim": HEAD_DIM,
                     "dtype": "float16", "window": WINDOW,
                     "remote_blocks": REMOTE_BLOCKS, "block": BLOCK},
           "iters": args.iters,
           "purpose": "把 measure_bridge_vs_full 测到的 21–31% E/N 惩罚归因到实现",
           "does_not_measure": ["模型级质量", "功率", "端到端生成"],
           "rows": rows}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out}")
    print("\n判读：block_loop ≫ float_mask ⇒ 惩罚在逐块 Python 循环；"
          "float_mask ≫ bool_mask ≈ plain ⇒ 惩罚在加法 mask 关掉了融合后端。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
