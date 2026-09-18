#!/usr/bin/env python3
"""DSA 稀疏的真实质量代价：PPL 曲线（**带空转护栏**）。

为什么必须重做
--------------
此前那批实验（2026-09 中旬）得到过一张表：

    window   PPL        vs Full   质量
    128      14629.65   100.3x    崩溃
    256      32.10      2.39x     掉点
    512      13.45      1.00x     无损
    1024     13.45      1.00x     无损
    2048     13.45      1.00x     无损

其中"无损"那三行**是空转的**，三条独立证据：

  1. 评测语料 `max_len=512`，而逐条 token 数只有 14~256；
     `_sasa_bool` 开头就是 `if Nk <= window: return torch.ones(...)`，
     于是 window >= 300 时**全部退回全连接**。PPL 13.4546 与 full 的 13.4550
     只差 0.0004，正是"算的就是 full"的指纹，不是"稀疏无损"的证据。
  2. 同一批实验的待办里就写着"查 Nk<=window 判断（长文本 window=512 应稀疏却=full）"。
  3. 另有诊断指出当时 DSA 走的是全因果路径，等价于 Full。

**本脚本用护栏把这件事钉死**：每条序列都汇报它是否真的被稀疏到
（`n_sparse` 计数）+ 实测 `kept_frac`，并断言 `kept_frac < 1`。
跑出来若 `sparse_rows == 0`，则 PPL 一律不得作为稀疏代价引用。

第二条纪律
----------
只报 **E/N（J/token）**，不报绝对功率。旧口径"功耗 −10.9%"其实是：
178.1 W / 49.9 tok/s = 3.569 J/tok 对 158.7 W / 43.5 tok/s = 3.648 J/tok
⇒ **每 token 反而多耗 2.2%**。低功率不等于省能量。

用法
----
    python remote/measure_dsa_ppl.py --dry-run
    python remote/measure_dsa_ppl.py --out /root/autodl-tmp/lever_audit/dsa_ppl.json
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CALLS = [0]
SPARSE_ROWS = [0]
KEPT_SUM = [0.0]
KEPT_N = [0]


def _install_guard() -> None:
    """包一层已注册的 dsa_sparse 接口，统计"这次到底有没有真稀疏"。"""
    import torch                                                            # noqa: PLC0415

    import casb.bridging.dsa_interface as di                                 # noqa: PLC0415

    orig = di.dsa_sparse_attention_forward

    def wrapped(module, query, key, value, attention_mask=None, **kw):
        CALLS[0] += 1
        nq, nk = int(query.shape[2]), int(key.shape[2])
        nwin = int(getattr(module, "dsa_window", 0) or 0)
        rb = getattr(module, "dsa_remote_blocks", None)
        rb = 2 if rb is None else int(rb)
        if nwin > 0 and nwin < nk:
            keep = di._sasa_bool(nq, nk, nwin, rb, device=query.device)
            frac = float(keep.float().mean())
            KEPT_SUM[0] += frac
            KEPT_N[0] += 1
            if frac < 1.0:
                SPARSE_ROWS[0] += 1
        else:
            KEPT_SUM[0] += 1.0
            KEPT_N[0] += 1
        return orig(module, query, key, value, attention_mask, **kw)

    di.ALL_ATTENTION_FUNCTIONS["dsa_sparse"] = wrapped


def plan(max_len: int, windows: list[int]) -> None:
    print("=" * 94)
    print("DSA 稀疏的真实质量代价：PPL 曲线（带空转护栏）")
    print("=" * 94)
    print(f"  max_len = {max_len}（**必须显著大于 window**，否则测的是 full）")
    print(f"  windows = {windows}")
    print()
    print("  每条序列都记录：是否真的被稀疏（kept_frac<1）+ 实际 kept_frac")
    print("  断言：接口被调用次数 > 0；至少一条序列真稀疏；否则 PPL 不得引用")
    print()
    print("  只报 E/N（J/token），不报绝对功率：低功率 ≠ 省能量。")
    print("  不测：端到端能量（另见 measure_bridge_vs_full.py）、功率。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="DSA 稀疏的 PPL 曲线（带空转护栏）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--parquet",
                    default="/root/autodl-tmp/wikitext/wikitext-103-raw-v1/"
                            "test-00000-of-00001.parquet")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/dsa_ppl.json")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--windows", type=int, nargs="+",
                    default=[0, 2048, 1536, 1024, 768, 512])
    ap.add_argument("--n-text", type=int, default=40)
    ap.add_argument("--remote-blocks", type=int, default=0,
                    help="0 = 纯因果窗口；>0 = 额外看若干条远程 key 带")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.max_len, args.windows)
        print("\n[dry-run] 未加载模型、未读语料、未写产物。")
        return 0

    import torch                                                            # noqa: PLC0415
    from datasets import load_dataset                                       # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer            # noqa: PLC0415

    from casb.bridging.dsa_interface import register_dsa_sparse_attn        # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    ds = load_dataset("parquet", data_files=args.parquet, split="train")
    raw = [t for t in ds["text"] if t.strip()]

    # ⚠️ 关键：**拼接成连续流再切块**，而不是直接取原始行。
    # wikitext 原始行很多只有 100~500 token；若逐行评测，`Nk <= window` 会让
    # window >= 行长 的臂全部退回全连接 —— 这正是旧表里那三个"无损"行的成因
    # （PPL 13.4546 与 full 13.4550 只差 0.0004，是"算的就是 full"的指纹）。
    # 切成固定 max_len 之后，每条序列的 Nk 恒等于 max_len，window 必然生效。
    stream_ids = tok("\n\n".join(raw), add_special_tokens=False)["input_ids"]
    chunks = [stream_ids[i:i + args.max_len]
              for i in range(0, len(stream_ids) - args.max_len, args.max_len)]
    chunks = chunks[:args.n_text]
    n_tok = [len(c) for c in chunks]
    print(f"[corpus] 流共 {len(stream_ids)} token，切成 {len(chunks)} 条 × {args.max_len}",
          flush=True)
    print(f"[corpus] 每条长度 min/median/max = {min(n_tok)}/{int(statistics.median(n_tok))}/{max(n_tok)}"
          f"   ← 恒等于 max_len，window 对每条都生效", flush=True)
    print(f"[corpus] 其中 > 512 的有 {sum(1 for n in n_tok if n > 512)} 条，"
          f"> 1024 的有 {sum(1 for n in n_tok if n > 1024)} 条", flush=True)

    def load(impl):
        return AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0",
            trust_remote_code=True, attn_implementation=impl).eval()

    def ppl(model):
        model.eval()
        tot_nll, tot_tok = 0.0, 0
        with torch.no_grad():
            for c in chunks:
                ids = torch.tensor([c], device="cuda:0")
                # 必须关 cache：否则生成路径的窗口语义与 prefill 不一致
                out = model(input_ids=ids, labels=ids, use_cache=False)
                if out.loss is None:
                    continue
                tot_nll += float(out.loss) * int(ids.shape[1])
                tot_tok += int(ids.shape[1])
        return math.exp(tot_nll / tot_tok) if tot_tok else float("nan"), tot_tok

    rows = []

    m_full = load("sdpa")
    p_full, n_eval = ppl(m_full)
    print(f"[full] PPL = {p_full:.4f}  (tokens={n_eval})", flush=True)
    del m_full
    torch.cuda.empty_cache()

    for w in args.windows:
        CALLS[0] = SPARSE_ROWS[0] = 0
        KEPT_SUM[0] = KEPT_N[0] = 0.0
        if w > 0:
            register_dsa_sparse_attn(window=w, remote_blocks=args.remote_blocks)
            m = load("dsa_sparse")
            for mod in m.modules():
                if mod.__class__.__name__.endswith("Attention"):
                    mod.dsa_window = w
                    mod.dsa_remote_blocks = args.remote_blocks
            _install_guard()
        else:
            m = load("sdpa")

        t0 = time.time()
        p, n_ev = ppl(m)
        dt = time.time() - t0
        kf = (KEPT_SUM[0] / KEPT_N[0]) if KEPT_N[0] else float("nan")
        label = "full" if w == 0 else f"w={w}"
        print(f"[{label}] PPL = {p:.4f}  ratio = {p / p_full:.3f}x  "
              f"calls={CALLS[0]}  真稀疏序列={SPARSE_ROWS[0]}  "
              f"kept_frac={kf:.4f}  {dt:.1f}s", flush=True)
        rows.append({"window": w, "ppl": p, "ratio_vs_full": p / p_full,
                     "tokens": n_ev, "calls": CALLS[0],
                     "sparse_sequences": SPARSE_ROWS[0], "kept_frac": kf,
                     "seconds": dt})
        del m
        torch.cuda.empty_cache()

    checks = []
    for r in rows:
        if r["window"] == 0:
            continue
        checks.append({"name": f"w{r['window']}_interface_called",
                       "ok": r["calls"] > 0, "observed": r["calls"]})
        checks.append({"name": f"w{r['window']}_really_sparse",
                       "ok": r["sparse_sequences"] > 0 and r["kept_frac"] < 1.0,
                       "observed": {"sparse_sequences": r["sparse_sequences"],
                                    "kept_frac": r["kept_frac"]},
                       "note": "若为 0/1.0 ⇒ 该行是 full 注意力，PPL 不得作为稀疏代价引用"})
    failed = [c for c in checks if not c["ok"]]
    print(f"\n断言：{len(checks) - len(failed)}/{len(checks)} 通过")
    for c in checks:
        print(f"  [{'OK ' if c['ok'] else 'FAIL'}] {c['name']}  {c.get('observed')}")
    if failed:
        print("  ⇒ 有断言未过：相关 PPL 行不得引用（空转/未生效）。")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "schema": "dsa_ppl/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "parquet": args.parquet,
        "max_len": args.max_len, "windows": args.windows,
        "n_text": len(chunks), "remote_blocks": args.remote_blocks,
        "corpus_token_stats": {"min": min(n_tok), "median": int(statistics.median(n_tok)),
                               "max": max(n_tok),
                               "over_512": sum(1 for n in n_tok if n > 512),
                               "over_1024": sum(1 for n in n_tok if n > 1024)},
        "purpose": "DSA 稀疏的真实质量代价，带『到底有没有真稀疏』的护栏",
        "why_redo": "旧表里 window>=512 的『无损』三行是空转：语料太短使 "
                    "`Nk <= window` 退回全连接，PPL 与 full 只差 0.0004",
        "does_not_measure": ["端到端能量", "功率", "长输出 decode"],
        "checks": checks, "rows": rows,
    }, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"[out] {out}")
    return 0 if not failed else 3


if __name__ == "__main__":
    raise SystemExit(main())
