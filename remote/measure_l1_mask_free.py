#!/usr/bin/env python3
"""④-L1 实测：把「不物化 causal mask」从 projection 变成**测量**。

赌注从哪来（两个已落盘的数，必须同窗口复核）
--------------------------------------------
  · `attention_share.json`：Qwen2.5-1.5B，ctx=16384，b=1，28 层 attention 模块合计
    **181.67 ms**，占端到端 **40.65%**。
  · `proto_prefill_blocksparse.json`：同几何的**裸 dense SDPA** 单层 4.512 ms
    ⇒ 28 层 126.3 ms。**181.67 / 126.3 = 1.44×**。

但 1.44× 里有一个**尚未排除的混淆**：基线量的是**整个 attention 模块**
（qkv 投影 + rope + SDPA + o_proj），原型量的是**裸 SDPA**。
按 FLOPs 估，16k 时投影只占模块约 10%，所以 mask 大概占 30% —— 那是**算出来的**。
本脚本用**同一模型、同一输入、同一窗口**的 A/B 把这一项单独量出来。

三条臂
------
  A `default`   transformers 默认：模型自己构造 causal mask 传给 SDPA
  B `maskfree`  抑制 causal mask ⇒ SDPA 内部取 `is_causal=True`（真正零 mask 物化）
                —— 这是 L1 的**上界**，但它用了私有 API（`_update_causal_mask`），
                   只能当测量手段，不是可交付形态
  C `flash`     `attn_implementation="flash_attention_2"` —— L1 的**可交付形态**
                （若环境未装 flash-attn，如实记 `available: false`，不静默跳过）

三条断言（缺一条这批数就不算数）
--------------------------------
  1. `mask_none_frac`：attention 模块收到的 `attention_mask is None` 的比例。
     A 期望 ≈0，B/C 期望 =1.0。**否则这条臂没生效，该臂结论作废**（= 纪律 4）。
  2. `max_abs_logit_diff(B, A) ≈ 0`：L1 是**精确**变换，不是近似。
     若 B 与 A 输出不同 ⇒ 说明被抑制掉的不只是 causal mask（比如 pad mask），结论作废。
  3. A 在 (1,16384) 上必须复现 181.67 ms（±10%）；否则基线漂移，禁止跨批比较。

明确不测
--------
  * 质量（PPL / 下游任务）—— L1 精确，理论上无质量影响，但本脚本不做质量实验
  * 功率与能量
  * 解码阶段（那是另一端，实测约 6%）
  * L2 块稀疏（近似，另算；见 `proto_prefill_blocksparse.py`）

用法
----
    python remote/measure_l1_mask_free.py --dry-run
    python remote/measure_l1_mask_free.py \
        --out /root/autodl-tmp/lever_audit/l1_maskfree.json
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

FILLER = ("Rayleigh scattering makes the sky blue because air molecules scatter short "
          "wavelengths far more strongly than long ones. ")

# 已有基线（旧机 / Qwen2.5-1.5B-Instruct / iters=10），用于漂移校验
BASELINE_ATTN_MS = 181.67
BASELINE_SHARE = 0.4065

# ---- hook 状态：模块级，避免闭包作用域与 ruff F821 ----
SPANS = []
OPEN_EVENTS = {}
MASK_NONE = []
QLEN = []


def _pre_hook(module, args, kwargs):
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    OPEN_EVENTS[id(module)] = ev

    am = kwargs.get("attention_mask", None)
    MASK_NONE.append(am is None)

    hs = kwargs.get("hidden_states", None)
    if hs is None and args:
        hs = args[0]
    try:
        QLEN.append(int(hs.shape[-2]))
    except Exception:
        pass


def _post_hook(module, args, kwargs, output):
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    start = OPEN_EVENTS.pop(id(module), None)
    if start is not None:
        SPANS.append((start, ev))


def _return_none(*args, **kwargs):
    """把 `_update_causal_mask` 换成这个 ⇒ attention 收到 `attention_mask=None`。"""
    return None


def _attach_hooks(model):
    n = 0
    for mod in model.modules():
        if mod.__class__.__name__.endswith("Attention"):
            mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
            mod.register_forward_hook(_post_hook, with_kwargs=True)
            n += 1
    return n


def _patch_maskfree(model):
    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "_update_causal_mask"):
        return False
    inner._update_causal_mask = _return_none
    return True


def _load(model_path, impl):
    from transformers import AutoModelForCausalLM                            # noqa: PLC0415
    kw = {"dtype": torch.bfloat16, "device_map": "cuda:0", "trust_remote_code": True}
    if impl is not None:
        kw["attn_implementation"] = impl
    return AutoModelForCausalLM.from_pretrained(model_path, **kw)


def _measure(model, ids, iters, warmup):
    MASK_NONE.clear()
    QLEN.clear()
    for _ in range(warmup):
        with torch.no_grad():
            model(ids, use_cache=False)
    totals, attns = [], []
    for _ in range(iters):
        SPANS.clear()
        torch.cuda.synchronize()
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        with torch.no_grad():
            model(ids, use_cache=False)
        e.record()
        torch.cuda.synchronize()
        totals.append(s.elapsed_time(e))
        attns.append(sum(a.elapsed_time(b) for a, b in SPANS))
    return statistics.median(totals), statistics.median(attns)


def _logits(model, ids):
    with torch.no_grad():
        out = model(ids, use_cache=False)
    return out.logits[:, -1, :].float().cpu()


def plan(cases, iters, arms) -> None:
    print("=" * 96)
    print("④-L1 实测：不物化 causal mask（A/B 同窗口，把 1.44× 从 projection 变成测量）")
    print("=" * 96)
    print(f"  臂：{arms}")
    print(f"  用例 (batch, ctx)：{cases}   每例 {iters} 次取中位，CUDA events 计时")
    print()
    print("  每条臂都断言：mask_none_frac（A≈0，B/C=1.0）、与 A 的 logits 等价、peak VRAM")
    print("  基线漂移闸：A 在 (1,16384) 上必须复现 181.67 ms ±10%")
    print()
    print("  不测：质量、功率、解码阶段、L2 块稀疏。")
    print("  B 用私有 API `_update_causal_mask`，只作测量上界；C 才是可交付形态。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="L1 不物化 mask 的同窗口 A/B 实测")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/l1_maskfree.json")
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--ctx", type=int, nargs="+", default=[16384])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--arms", nargs="+", default=["default", "maskfree", "flash"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cases = [(b, c) for b in args.batch for c in args.ctx]
    if args.dry_run:
        plan(cases, args.iters, args.arms)
        print("\n[dry-run] 未加载模型、未计时、未写产物。")
        return 0

    from transformers import AutoTokenizer                                     # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < max(args.ctx):
        text += FILLER
    ids_all = tok(text, add_special_tokens=False)["input_ids"]

    ids_by_case = {
        (b, c): torch.tensor([ids_all[:c]] * b, device="cuda:0") for b, c in cases
    }
    probe_ids = torch.tensor([ids_all[:1024]], device="cuda:0")

    results: dict = {}
    ref_logits = None

    for arm in args.arms:
        impl = "flash_attention_2" if arm == "flash" else ("sdpa" if arm == "default" else None)
        print(f"\n{'=' * 96}\n[arm] {arm}  (attn_implementation={impl})\n{'=' * 96}", flush=True)
        try:
            model = _load(args.model, impl)
        except Exception as exc:                    # flash 不可用时如实记录，不静默跳过
            msg = f"{type(exc).__name__}: {exc}"
            print(f"  [unavailable] {arm}: {msg}", flush=True)
            results[arm] = {"available": False, "reason": msg}
            continue

        model.eval()
        patched = False
        if arm == "maskfree":
            patched = _patch_maskfree(model)
            print(f"  _update_causal_mask 已替换：{patched}", flush=True)

        n_attn = _attach_hooks(model)
        print(f"  挂上 hook 的 attention 模块数：{n_attn}", flush=True)

        lg = _logits(model, probe_ids)
        if ref_logits is None:
            ref_logits = lg

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        rows = []
        print(f"\n{'batch':>6}{'ctx':>7}{'总 ms':>10}{'attn ms':>10}{'份额':>9}"
              f"{'maskNone':>10}{'qlen':>7}", flush=True)
        for b, c in cases:
            ids = ids_by_case[(b, c)]
            tot, att = _measure(model, ids, args.iters, args.warmup)
            mn = (sum(1 for x in MASK_NONE if x) / len(MASK_NONE)) if MASK_NONE else float("nan")
            ql = QLEN[0] if QLEN else -1
            share = att / tot if tot else float("nan")
            rows.append({"batch": b, "ctx": c, "total_ms": tot, "attn_ms": att,
                         "attn_share": share, "mask_none_frac": mn, "q_len_seen": ql,
                         "n_attn_modules": n_attn})
            print(f"{b:>6}{c:>7}{tot:>10.2f}{att:>10.2f}{share:>8.1%}"
                  f"{mn:>10.3f}{ql:>7}", flush=True)

        peak = torch.cuda.max_memory_allocated() / 2**20
        diff = float((lg - ref_logits).abs().max()) if ref_logits is not None else float("nan")
        print(f"  peak_allocated = {peak:.1f} MiB   max|logits - default| = {diff:.3e}", flush=True)

        results[arm] = {"available": True, "attn_implementation": impl,
                        "patched": patched, "peak_allocated_mib": peak,
                        "max_abs_logit_diff_vs_first_arm": diff, "cases": rows}

        del model
        torch.cuda.empty_cache()

    # ---- 同窗口对比 ----
    base = results.get("default", {})
    base_rows = {(r["batch"], r["ctx"]): r for r in base.get("cases", [])} if base.get("available") else {}
    comparison = {}
    for arm in args.arms:
        r = results.get(arm, {})
        if not r.get("available") or arm == "default":
            continue
        per_case = []
        for row in r["cases"]:
            key = (row["batch"], row["ctx"])
            br = base_rows.get(key)
            if not br:
                continue
            sp = br["attn_ms"] / row["attn_ms"] if row["attn_ms"] else float("nan")
            per_case.append({
                "batch": key[0], "ctx": key[1],
                "attn_ms_default": br["attn_ms"], "attn_ms_arm": row["attn_ms"],
                "attn_speedup": sp,
                "attn_share_after": row["attn_share"],
                "e2e_gain_projection": br["attn_share"] * (1 - 1 / sp) if sp == sp and sp else None,
                "mask_none_frac_default": br["mask_none_frac"],
                "mask_none_frac_arm": row["mask_none_frac"],
                "max_abs_logit_diff_vs_default": r["max_abs_logit_diff_vs_first_arm"],
            })
        comparison[arm] = per_case

    # ---- 断言闸 ----
    checks = []
    b116 = base_rows.get((1, 16384))
    if b116:
        drift = abs(b116["attn_ms"] - BASELINE_ATTN_MS) / BASELINE_ATTN_MS
        checks.append({"name": "baseline_reproduces_181.67ms", "ok": drift <= 0.10,
                       "observed": b116["attn_ms"], "expected": BASELINE_ATTN_MS,
                       "rel_drift": drift})
        checks.append({"name": "baseline_share_reproduces_0.4065",
                       "ok": abs(b116["attn_share"] - BASELINE_SHARE) <= 0.05,
                       "observed": b116["attn_share"], "expected": BASELINE_SHARE})
    # 前提断言：默认臂**确实**在物化 mask。若它本来就是 None，则 L1 的前提被否证，
    # 加速比必然 ≈1.0 —— 那是发现，不是错误，但结论要翻转，绝不能照抄 projection。
    if base.get("available"):
        for row in base["cases"]:
            checks.append({
                "name": f"default_materializes_mask_b{row['batch']}_c{row['ctx']}",
                "ok": row["mask_none_frac"] == 0.0,
                "observed": row["mask_none_frac"], "expected": 0.0,
                "note": "若为 1.0 ⇒ 默认臂本来就不物化 mask，L1 无收益，projection 作废"})
    for arm in args.arms:
        r = results.get(arm, {})
        if not r.get("available") or arm == "default":
            continue
        fracs = [c["mask_none_frac"] for c in r["cases"]]
        checks.append({"name": f"{arm}_actually_ran_mask_free",
                       "ok": all(f == 1.0 for f in fracs), "observed": fracs})
        checks.append({"name": f"{arm}_outputs_equivalent_to_default",
                       "ok": r["max_abs_logit_diff_vs_first_arm"] < 1e-2,
                       "observed": r["max_abs_logit_diff_vs_first_arm"]})

    failed = [c for c in checks if not c["ok"]]
    print(f"\n{'=' * 96}")
    print(f"断言：{len(checks) - len(failed)}/{len(checks)} 通过")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c.get('observed')}")
    if failed:
        print("  ⇒ 有断言未过：相关结论不得引用。")
    print("=" * 96)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "l1_maskfree/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "ctx": args.ctx, "batch": args.batch,
        "iters": args.iters, "warmup": args.warmup, "arms": args.arms,
        "purpose": "把「不物化 causal mask」从 projection 变成同窗口 A/B 实测",
        "baseline_reference": {"attn_ms": BASELINE_ATTN_MS, "attn_share": BASELINE_SHARE,
                               "source": "attention_share.json (同机、同模型、iters=10)"},
        "confound_resolved": ("基线量的是整个 attention 模块、原型量的是裸 SDPA；"
                              "本脚本用同一模型同一输入的 A/B 把 mask 这一项单独分离"),
        "arm_semantics": {"default": "transformers 默认，模型自造 causal mask",
                          "maskfree": "抑制 _update_causal_mask ⇒ SDPA is_causal=True（L1 上界，私有 API）",
                          "flash": "attn_implementation=flash_attention_2（L1 可交付形态）"},
        "does_not_measure": ["质量/PPL/下游任务", "功率与能量", "解码阶段", "L2 块稀疏（近似）"],
        "checks": checks,
        "results": results,
        "comparison": comparison,
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
