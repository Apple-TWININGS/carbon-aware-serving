#!/usr/bin/env python3
"""④ 16k prefill 稀疏算子原型：块稀疏到底省不省。

为什么需要它
------------
`probe_attention_share.py` 已把「要不要做注意力稀疏化」变成查表（实测）：

    ctx      batch=1   batch=8
    1024      25.14%    19.05%
    4096      27.33%    23.24%
    16384     40.65%    39.05%

按本仓库自己的 Amdahl 闸，>30% 才值得当一等手段 —— 16k 满足，所以必须真做一次。

但 `casb/bridging/dsa_interface.py` 的现状**不是稀疏**：

    mask[~keep] = float("-inf")
    return mask[None, None, :, :].expand(batch, heads, Nq, Nk).contiguous()

它把 mask **稠密展开**到 (b, h, Nq, Nk) 再交给 dense SDPA。dense SDPA 仍然
算满 QKᵀ，被掩掉的块照样乘一遍再加 -inf。**一个 FLOP 都没省**
（= 对照表里的缺陷 ②：从不跳过贵的那一步的「稀疏」算子）。

本脚本测三条路，同一窗口内对比
------------------------------
  A dense       F.scaled_dot_product_attention(is_causal=True) —— 现状基线
  B dense_mask  现状 DSA 做法：~keep 置 -inf 后仍走 dense SDPA
                → 预期与 A 相当或更慢，用来**量化**「零收益」这件事
  C flex_block  torch FlexAttention + BlockMask —— 生成内核**真的跳过**
                全掩码块，是唯一可能省下 FLOP 的路

三条断言（缺一条这批数就不算数）
--------------------------------
  1. kept_frac < 1                 —— 否则根本没稀疏
  2. C 的输出 != A 的输出           —— 否则说明稀疏没生效（同 HCG 死路径事故）
  3. C 与 A 的最大相对误差可报       —— 稀疏是近似，不报误差就是隐藏代价

明确不测
--------
  * 质量（PPL/下游任务）—— 那是另一个实验，本脚本只回答「算子省不省时间」
  * 功率与能量 —— 端到端能效取决于整网，不取决于单个 kernel

端到端口径
----------
  本脚本给出的是**算子级**加速比与一条显式标注为 projection 的端到端推算：
      e2e_gain = attn_share × (1 - 1/speedup)
  真正的端到端测量必须把 flex 挂进模型（下一步），在此之前不得当作实测引用。
"""
from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

# 与 Qwen2.5-1.5B-Instruct 的真实 prefill 几何一致：
# 12 个 Q head、2 个 KV head（GQA 6:1）、head_dim 128。
# 用真几何而不是随机形状，否则加速比不可比。
N_Q_HEADS = 12
N_KV_HEADS = 2
HEAD_DIM = 128


def make_mask_mod(window: int, remote_block: int, remote_stride: int):
    """块友好的稀疏模式：局部窗口 + 周期性远程块。

    两个设计约束（否则省不下来）：
      * 远程块必须**按块对齐**（kv_idx % stride < block）。若用「每 stride 取一个
        token」这类非对齐模式，BlockMask 会退化成几乎全 True，一块都跳不掉。
      * 模式必须对同一 q 块内的所有 query 一致，这样内核才能按块跳过。
    """
    def mask_mod(b, h, q_idx, kv_idx):
        causal = q_idx >= kv_idx
        local = (q_idx - kv_idx) <= window
        remote = (kv_idx % remote_stride) < remote_block
        return causal & (local | remote)
    return mask_mod


def kept_fraction(mask_mod, q_len: int, k_len: int, chunk: int = 2048,
                  device: str = "cuda") -> float:
    """用稠密网格数出真实保留比例（分块算，避免 16k² 布尔占满显存）。"""
    q = torch.arange(q_len, device=device).view(-1, 1)
    kv = torch.arange(k_len, device=device).view(1, -1)
    total = 0
    for s in range(0, q_len, chunk):
        e = min(s + chunk, q_len)
        total += int(mask_mod(0, 0, q[s:e], kv).sum().item())
    return total / (q_len * k_len)


def bench(fn, iters: int, warmup: int = 3) -> float:
    """返回中位耗时（ms）。用中位数而非均值：首调用含编译/缓存抖动。"""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(ts)


def run_case(batch: int, ctx: int, args) -> dict:
    dev = "cuda"
    q = torch.randn(batch, N_Q_HEADS, ctx, HEAD_DIM, device=dev,
                    dtype=torch.bfloat16)
    k = torch.randn(batch, N_KV_HEADS, ctx, HEAD_DIM, device=dev,
                    dtype=torch.bfloat16)
    v = torch.randn(batch, N_KV_HEADS, ctx, HEAD_DIM, device=dev,
                    dtype=torch.bfloat16)
    scale = HEAD_DIM ** -0.5

    mask_mod = make_mask_mod(args.window, args.remote_block, args.remote_stride)
    kept = kept_fraction(mask_mod, ctx, ctx)

    # --- A dense（现状基线，flash 内核，无 mask 物化）---
    # 用 functools.partial 而非闭包：ruff F821 会把闭包捕获的 q/k/v 报成未绑定名，
    # 让 tests/test_undefined_names.py 变红（本仓库的守卫确实抓到了这一点）。
    a_dense = functools.partial(F.scaled_dot_product_attention, q, k, v,
                                is_causal=True, scale=scale, enable_gqa=True)
    with torch.no_grad():
        out_a = a_dense()
    ms_a = bench(a_dense, args.iters)

    row = {
        "batch": batch, "ctx": ctx,
        "kept_frac": kept,
        "window": args.window,
        "remote_block": args.remote_block,
        "remote_stride": args.remote_stride,
        "dense_ms": ms_a,
        # FLOP 口径：QKᵀ + PV，因果近似折半；GQA 下 Q head 数决定计算量
        "dense_tflops": (2 * 2 * batch * N_Q_HEADS * ctx * ctx * HEAD_DIM / 2)
                        / (ms_a * 1e-3) / 1e12,
    }

    # --- B dense_mask（现状 DSA 做法：物化稠密 mask，一个 FLOP 都不省）---
    # 只在 batch=1 跑：b=8、16k 的 (1,1,16384,16384) bf16 mask = 4.3 GB，
    # 且它本来就只是用来证明「零收益」，不需要铺满。
    if batch == 1:
        try:
            i = torch.arange(ctx, device=dev).view(-1, 1)
            j = torch.arange(ctx, device=dev).view(1, -1)
            keep = mask_mod(0, 0, i, j)
            bias = torch.zeros(ctx, ctx, device=dev, dtype=torch.bfloat16)
            bias[~keep] = float("-inf")
            bias = bias[None, None, :, :].expand(batch, N_Q_HEADS, ctx, ctx).contiguous()

            b_dense_mask = functools.partial(
                F.scaled_dot_product_attention, q, k, v, attn_mask=bias,
                scale=scale, enable_gqa=True, is_causal=False)
            with torch.no_grad():
                out_b = b_dense_mask()
            ms_b = bench(b_dense_mask, args.iters)
            row["dense_mask_ms"] = ms_b
            row["dense_mask_vs_dense"] = ms_b / ms_a
            row["dense_mask_delta"] = float((out_b.float() - out_a.float()).abs().max())
            del bias, out_b
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as e:      # noqa: PERF203
            row["dense_mask_ms"] = None
            row["dense_mask_note"] = f"OOM: {str(e)[:80]}"

    # --- C flex_block（真的跳过全掩码块）---
    try:
        from torch.nn.attention.flex_attention import (create_block_mask,
                                                       flex_attention)
        flex_compiled = torch.compile(flex_attention, dynamic=False)
        bm = create_block_mask(mask_mod, batch, N_Q_HEADS, ctx, ctx,
                               device=dev, BLOCK_SIZE=args.block_size)

        c_flex = functools.partial(flex_compiled, q, k, v, block_mask=bm,
                                   scale=scale, enable_gqa=True)
        with torch.no_grad():
            out_c = c_flex()
            torch.cuda.synchronize()
            ms_c = bench(c_flex, args.iters)
        row["flex_ms"] = ms_c
        row["flex_speedup"] = ms_a / ms_c
        row["flex_vs_dense_maxabs"] = float((out_c.float() - out_a.float()).abs().max())
        rel = (out_c.float() - out_a.float()).abs() / (out_a.float().abs() + 1e-3)
        row["flex_vs_dense_rel_p99"] = float(rel.flatten().kthvalue(
            max(1, int(rel.numel() * 0.99))).values)
        # 断言 2：稀疏必须真的改变了输出
        row["sparse_is_live"] = bool(row["flex_vs_dense_maxabs"] > 0.0)
        row["e2e_gain_projection"] = None      # 由 main 用实测份额填
        del out_c, bm
        torch.cuda.empty_cache()
    except Exception as e:                          # noqa: BLE001
        row["flex_ms"] = None
        row["flex_error"] = f"{type(e).__name__}: {str(e)[:200]}"

    del q, k, v, out_a
    torch.cuda.empty_cache()
    return row


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",
                    default="/root/autodl-tmp/lever_audit/prefill_blocksparse.json")
    ap.add_argument("--ctx", type=int, nargs="+", default=[4096, 16384])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--window", type=int, default=2048)
    ap.add_argument("--remote-block", type=int, default=512)
    ap.add_argument("--remote-stride", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--share-json",
                    default="/root/autodl-tmp/lever_audit/attention_share.json",
                    help="实测的注意力份额产物，用于把算子加速比换算成端到端 projection")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("=" * 78)
    print("16k prefill 块稀疏算子原型：真的跳过块 vs 只是换个 mask")
    print("=" * 78)
    print(f"  几何: Q heads={N_Q_HEADS}  KV heads={N_KV_HEADS}  "
          f"head_dim={HEAD_DIM}  GQA={N_Q_HEADS // N_KV_HEADS}:1")
    print(f"  稀疏: 局部窗口 {args.window} + 每 {args.remote_stride} 取 "
          f"{args.remote_block}（块对齐）  BlockMask 块={args.block_size}")
    print(f"  ctx={args.ctx}  batch={args.batch}  iters={args.iters}")

    if args.dry_run:
        mm = make_mask_mod(args.window, args.remote_block, args.remote_stride)
        for ctx in args.ctx:
            print(f"  [dry-run] ctx={ctx:<6} 解析保留比例={kept_fraction(mm, ctx, ctx):.4f}")
        print("  [dry-run] 未启动任何 kernel")
        return 0

    # 把实测份额读进来，用于端到端 projection（不读则明确报 None）
    shares = {}
    try:
        d = json.loads(Path(args.share_json).read_text(encoding="utf-8"))
        for r in d.get("rows", []):
            shares[(r["batch"], r["ctx"])] = r["attn_share"]
        print(f"  [share] 读到 {len(shares)} 行实测份额 ← {args.share_json}")
    except Exception as e:                                    # noqa: BLE001
        print(f"  [share] 读不到实测份额（{type(e).__name__}），"
              f"端到端 projection 将留空")

    rows = []
    for ctx in args.ctx:
        for batch in args.batch:
            print(f"\n  --- batch={batch} ctx={ctx} ---", flush=True)
            r = run_case(batch, ctx, args)
            r["attn_share_measured"] = shares.get((batch, ctx))
            if r.get("flex_ms") and r.get("attn_share_measured"):
                # 显式标注：这是 projection，不是实测端到端
                r["e2e_gain_projection"] = r["attn_share_measured"] * (
                    1.0 - 1.0 / r["flex_speedup"])
            rows.append(r)
            print(f"      kept_frac={r['kept_frac']:.4f}  "
                  f"dense={r['dense_ms']:.3f}ms", end="")
            if r.get("dense_mask_ms"):
                print(f"  dense_mask={r['dense_mask_ms']:.3f}ms "
                      f"({r['dense_mask_vs_dense']:.2f}× dense)", end="")
            if r.get("flex_ms"):
                print(f"  flex={r['flex_ms']:.3f}ms "
                      f"({r['flex_speedup']:.2f}× dense)", end="")
            if r.get("flex_error"):
                print(f"  flex 失败: {r['flex_error']}", end="")
            print(flush=True)
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(
                {"schema": "prefill_blocksparse/1",
                 "geometry": {"q_heads": N_Q_HEADS, "kv_heads": N_KV_HEADS,
                              "head_dim": HEAD_DIM},
                 "sparsity": {"window": args.window,
                              "remote_block": args.remote_block,
                              "remote_stride": args.remote_stride,
                              "block_size": args.block_size},
                 "does_not_measure": ["质量", "功率", "解码阶段"],
                 "e2e_note": ("e2e_gain_projection 是 projection（份额×算子加速），"
                              "不是实测端到端；实测需把 flex 挂进模型"),
                 "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n" + "=" * 78)
    print("汇总")
    print("=" * 78)
    print(f"  {'batch':>5}{'ctx':>7}{'kept':>8}{'dense':>10}{'dense_mask':>12}"
          f"{'flex':>10}{'加速':>8}{'端到端 projection':>18}")
    for r in rows:
        dm = f"{r['dense_mask_ms']:.3f}" if r.get("dense_mask_ms") else "-"
        fx = f"{r['flex_ms']:.3f}" if r.get("flex_ms") else "-"
        sp = f"{r['flex_speedup']:.2f}×" if r.get("flex_speedup") else "-"
        pr = (f"{r['e2e_gain_projection'] * 100:.1f}%"
              if r.get("e2e_gain_projection") else "-")
        print(f"  {r['batch']:>5}{r['ctx']:>7}{r['kept_frac']:>8.4f}"
              f"{r['dense_ms']:>10.3f}{dm:>12}{fx:>10}{sp:>8}{pr:>18}")

    print(f"\n  [write] {args.out}")
    print("  判据：kept_frac<1 且 flex 输出!=dense 输出 才说明稀疏是活的；")
    print("        端到端一栏是 projection，挂进模型的实测是下一步。")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
