#!/usr/bin/env python3
"""决定性前置探针：DSA 稀疏接口在 transformers 5.x 下**到底有没有被调用**。

为什么这个探针必须先跑
----------------------
`casb/bridging/dsa_interface.py` 里留着一行历史诊断（原作者写于 transformers 5.16.1）：

    register() 在 transformers 5.16.1 可能不生效，导致 get_interface('dsa_sparse', eager)
    回退到 eager，DSA 从未被调用（PPL 崩的根源）。

也就是说：当年"装上稀疏算子就 PPL 爆炸"**有两个已定位原因**，其中一个是
**注册静默失效 ⇒ 接口压根没跑**。因此任何声称"测过 DSA 稀疏"的实验，
**第一步必须证明接口真的被调用了**，否则后面所有数字都在测别的东西。

本脚本只回答这一件事，不测质量、不测速度。

判据（写死，避免事后解释）
--------------------------
  · `calls > 0`                      —— 接口真被调用。=0 ⇒ 静默回退，一切结论作废
  · `resolved == 'dsa_sparse'`       —— config 真的把接口解析成了 dsa_sparse
  · `mask_none_frac`                 —— 父层传下来的 attention_mask 是否为 None
                                        （2026-09-18 L1 实测：sdpa 因果路径传 None，
                                         这决定了 dsa_interface 里那个 `if attention_mask
                                         is not None` 合并分支是否形同虚设）
  · `logits_cos_vs_full`             —— 只在 calls>0 时才有意义

用法
----
    python remote/probe_dsa_interface_live.py --dry-run
    python remote/probe_dsa_interface_live.py \
        --out /root/autodl-tmp/lever_audit/dsa_iface_live.json --ctx 2048 --window 512
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FILLER = ("Rayleigh scattering makes the sky blue because air molecules scatter short "
          "wavelengths far more strongly than long ones. ")

MASK_NONE = []
TRACE = []


def _install_trace() -> int:
    """把已注册的 dsa_sparse 接口包一层，记录每次调用真正构造出的掩码统计。

    为什么必须追踪而不能靠推理：2026-09-18 出现过一个自相矛盾的观测 ——
    `rb=2, window=1536` 时远程带覆盖了全部 key（keep 应 = 纯因果），输出本应等于 full，
    实测 cos 却仍是 −0.04。**分歧点必须在现场量，不能在纸面上推。**
    """
    import torch                                                             # noqa: PLC0415

    import casb.bridging.dsa_interface as di                                  # noqa: PLC0415

    orig = di.dsa_sparse_attention_forward

    def wrapped(module, query, key, value, attention_mask=None, **kw):
        """注意：transformers 5.x 用 **位置参数** 调接口 —— (self, q, k, v, attention_mask, ...)。

        这正是本次踩到的坑：早先的 L1 探针用 `kwargs.get("attention_mask")` 判断 mask 是否为
        None，而该值可能是位置传进来的，于是**永远读成 None**。这里改成直接读第 5 个位置参数。
        """
        Nq, Nk = int(query.shape[2]), int(key.shape[2])
        nwin = int(getattr(module, "dsa_window", 0) or 0)
        rb = getattr(module, "dsa_remote_blocks", None)
        rb = 2 if rb is None else int(rb)
        rec = {"Nq": Nq, "Nk": Nk, "nwin": nwin, "rb": rb,
               "iface_mask_is_none": attention_mask is None,
               "iface_mask_shape": (None if attention_mask is None
                                    else list(attention_mask.shape)),
               "iface_mask_dtype": (None if attention_mask is None
                                    else str(attention_mask.dtype))}
        if nwin <= 0 or nwin >= Nk:
            rec["path"] = "native"
        else:
            keep = di._sasa_bool(Nq, Nk, nwin, rb, device=query.device)
            rec["path"] = "sparse"
            rec["keep_frac"] = float(keep.float().mean())
            rows = keep.sum(dim=1)
            full = torch.arange(1, Nq + 1, device=keep.device, dtype=rows.dtype)
            rec["full_causal_row_frac"] = float((rows == full).float().mean())
        TRACE.append(rec)
        return orig(module, query, key, value, attention_mask, **kw)

    di.ALL_ATTENTION_FUNCTIONS["dsa_sparse"] = wrapped
    return 1


def _pre_hook(module, args, kwargs):
    MASK_NONE.append(kwargs.get("attention_mask", None) is None)


def plan(ctx: int, window: int) -> None:
    print("=" * 90)
    print("DSA 接口存活探针：接口到底有没有被调用？")
    print("=" * 90)
    print(f"  ctx={ctx}  window={window}")
    print()
    print("  步骤：注册 dsa_sparse → 设置 config._attn_implementation → 前向一次")
    print("  断言：calls > 0（否则就是静默回退 eager，PPL 崩的那个根因仍在）")
    print("  同时记录：config 解析结果、父层传入的 attention_mask 是否为 None")
    print()
    print("  不测：质量、PPL、速度。本探针只回答『有没有跑』。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="DSA 接口存活探针")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/dsa_iface_live.json")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--remote-blocks", type=int, default=2,
                    help="0 = 关掉 remote 逻辑，掩码退化成纯因果窗口（用于证伪实验）")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.ctx, args.window)
        print("\n[dry-run] 未加载模型、未注册接口、未写产物。")
        return 0

    import torch                                                              # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer              # noqa: PLC0415

    from casb.bridging.dsa_interface import (                                 # noqa: PLC0415
        get_call_count, register_dsa_sparse_attn)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < args.ctx:
        text += FILLER
    ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"][:args.ctx]],
                       device="cuda:0")

    def load(impl):
        return AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=True, attn_implementation=impl).eval()

    def logits(model):
        with torch.no_grad():
            return model(ids, use_cache=False).logits[:, -1, :].float().cpu()

    # ---- 基线：原生 sdpa ----
    m_full = load("sdpa")
    lg_full = logits(m_full)
    print(f"[full] 原生 sdpa 前向完成，logits {tuple(lg_full.shape)}", flush=True)
    del m_full
    torch.cuda.empty_cache()

    # ---- 注册 + 换实现 ----
    ok = register_dsa_sparse_attn(window=args.window, remote_blocks=args.remote_blocks)
    print(f"[register] dsa_sparse 注册返回 {ok}  remote_blocks={args.remote_blocks}", flush=True)

    before = get_call_count()
    _install_trace()
    m_dsa = load("dsa_sparse")
    resolved = getattr(getattr(m_dsa, "config", None), "_attn_implementation", None)

    MASK_NONE.clear()
    n_hooked = 0
    for mod in m_dsa.modules():
        if mod.__class__.__name__.endswith("Attention"):
            mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
            n_hooked += 1
            # 把 DSA 参数打到模块上（dsa_interface 读 module.dsa_window）
            mod.dsa_window = args.window
            mod.dsa_remote_blocks = args.remote_blocks

    lg_dsa = logits(m_dsa)
    after = get_call_count()
    calls = after - before

    cos = float(torch.cosine_similarity(lg_full.reshape(-1), lg_dsa.reshape(-1), dim=0))
    maxabs = float((lg_full - lg_dsa).abs().max())
    mask_none_frac = (sum(1 for x in MASK_NONE if x) / len(MASK_NONE)) if MASK_NONE else float("nan")

    # ---- 现场追踪：接口每次调用实际构造的掩码 ----
    native_calls = sum(1 for r in TRACE if r.get("path") == "native")
    sparse_calls = [r for r in TRACE if r.get("path") == "sparse"]
    kf = sorted({round(r["keep_frac"], 6) for r in sparse_calls}) if sparse_calls else []
    fc = sorted({round(r["full_causal_row_frac"], 6) for r in sparse_calls}) if sparse_calls else []
    print(f"\n  [trace] 调用 {len(TRACE)} 次：native {native_calls} / sparse {len(sparse_calls)}")
    print(f"  [trace] sparse 调用里 keep_frac 取值集合 : {kf if kf else '—'}")
    print(f"  [trace] sparse 调用里『整行全因果』占比   : {fc if fc else '—'}")
    iface_none = sorted({bool(r.get("iface_mask_is_none")) for r in TRACE})
    iface_note = sorted({str(r.get("iface_mask_shape")) + "/" + str(r.get("iface_mask_dtype"))
                         for r in TRACE})
    print(f"  [trace] 接口第 5 个位置参数 mask is None : {iface_none}")
    print(f"  [trace] 接口收到的 mask 形状/dtype        : {iface_note}")
    print(f"  [trace] 首次调用详情 : {TRACE[0] if TRACE else '—'}")

    print(f"\n{'=' * 90}")
    print(f"  requests 到 dsa_sparse 接口  : {calls}")
    print(f"  config._attn_implementation : {resolved}")
    print(f"  挂 hook 的 attention 模块数 : {n_hooked}")
    print(f"  attention_mask is None 比例 : {mask_none_frac}")
    print(f"  logits cos vs full          : {cos:.6f}   max|Δ| = {maxabs:.4e}")
    print(f"{'=' * 90}")

    checks = [
        {"name": "interface_actually_called", "ok": calls > 0, "observed": calls,
         "note": "=0 ⇒ 静默回退（当年 PPL 崩的根因），后续一切结论作废"},
        {"name": "config_resolves_to_dsa_sparse", "ok": resolved == "dsa_sparse",
         "observed": resolved},
    ]
    failed = [c for c in checks if not c["ok"]]
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c['observed']}")
    if failed:
        print("  ⇒ 有断言未过：**不得**基于本配置报告任何保真/PPL/速度结论。")
    print("=" * 90)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "dsa_iface_live/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "ctx": args.ctx, "window": args.window,
        "purpose": "证明 DSA 稀疏接口在 transformers 5.x 下是否真的被调用（静默回退守卫）",
        "does_not_measure": ["质量", "PPL", "速度", "功率"],
        "calls": calls, "config_attn_implementation": resolved,
        "n_attn_modules_hooked": n_hooked, "mask_none_frac": mask_none_frac,
        "logits_cos_vs_full": cos, "logits_max_abs_diff": maxabs,
        "checks": checks,
        "trace_summary": {
            "calls": len(TRACE), "native_calls": native_calls,
            "sparse_calls": len(sparse_calls),
            "keep_frac_values": kf, "full_causal_row_frac_values": fc,
            "first_call": TRACE[0] if TRACE else None,
        },
        "trace": TRACE[:8],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
