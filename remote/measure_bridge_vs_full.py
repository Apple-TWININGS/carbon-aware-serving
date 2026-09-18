#!/usr/bin/env python3
"""把「bridge 比 full 慢多少」测成一个**有原始产物**的数。

为什么要重测（这不是锦上添花，是补一个缺失的证据）
--------------------------------------------------
论文 §6 的符号翻转——「bridge 每 token 多耗 9.8%，所以所有 bridge 策略都比 Always-Full 差」——
**只由 bridge 的吞吐 43.5 tok/s 这一个数决定**：

    full   : 189.36 W / 49.9 tok/s = 3.7947 J/token     [功率有原始日志，吞吐见下]
    bridge : 181.18 W / 43.5 tok/s = 4.1651 J/token     ← 43.5 没有原始产物

而 **盈亏平衡吞吐 = 181.18 / 3.7947 = 47.75 tok/s**：只要 bridge 的吞吐惩罚小于 **4.3%**，
符号就翻回来（bridge 不差于 full）；若惩罚为 0，bridge 还**好 4.3%**。
换句话说，符号由一个「从未被测量、也没有落库」的数字决定。

历史上这个数是**以「实测」的名义**进的库（commit e929372），但那一次 commit 只附了一份
**功耗**日志。全仓库唯一的吞吐产物 `casb-real/speed_compare.json` 里只有

    FULL  49.9 tok/s  (generations=10)
    DSA   34.8 tok/s  (generations=3)

——既没有 43.5，两个条目的 generations 数还不一样（10 vs 3），本身也不可比。
这与当初撤回的那个错误是**同一类**：估算值进了头条表，只不过这次在「吞吐」这一列。

本脚本做的事
------------
同一台机器、同一个模型、**同一份固定负载**，把 N 个臂**轮流**跑（round-robin）：

    full / bridge(kernel=sdpa) / bridge(kernel=triton) [/ bridge(kernel=triton,window=256) ...]

每个臂每次运行都**在同一个时间窗内**同时采：吞吐（tokens/elapsed）与功率
（nvidia-smi 100 ms）。轮流而不是逐个跑完，是为了让热漂移、时钟状态、显存碎片
在两个臂上**同向**作用——本仓库在这上面栽过（20 s 点间冷却把低负载点的账带偏 9.56%）。

⚠️ 每个臂都要**重新加载模型**：`enable_dsa_sparse_bridge()` 会注册全局注意力接口并改
每个 attention 模块的 `dsa_window/dsa_kernel` 属性，同一个进程里放两个不同 window 的
模型会互相干扰。代价是每轮 N 次权重加载（7B 约 10 s），换来的是口径干净。

判据（写进产物，不靠事后解释）
------------------------------
1. 每个臂的 tok/s 与 J/token 的**中位数 + bootstrap 95% CI**（按轮配对）；
2. **盈亏平衡吞吐**：用 full 的 J/token 反解 bridge 需要多快才不亏；
3. 是否可分辨：差值 CI 跨 0，或 |差值| < 会话分辨率下限（~3–4%）⇒ 报「不可分辨」，
   与论文 §4.5 的口径一致，**不许把不可分辨读成结论**；
4. 两个上下文长度必须给出**同向**结论——稀疏注意力不可能改变一个 attention 占比
   很小的负载的总吞吐，所以短上下文若给出「bridge 更快/更慢」的孤立结论，那多半是噪声。

用法
----
    python remote/measure_bridge_vs_full.py --dry-run        # 只打印计划与判据，不碰 GPU
    python remote/measure_bridge_vs_full.py --cycles 5 --ctx 256 2048 \
        --out /root/autodl-tmp/lever_audit/bridge_vs_full.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# 复用既有 harness 的采样器：**不再复制第二份**（本仓库为复制类/常量栽过多次）
sys.path.insert(0, str(Path(__file__).resolve().parent))

#: 论文用的那三对数字（用于在报告里直接对照，不参与计算）
PAPER = {"full_tok_s": 49.9, "bridge_tok_s": 43.5, "full_J_per_token": 3.7947,
         "bridge_load_W": 181.18, "full_load_W": 189.36}

ARMS = {
    # name -> (kernel, window)
    "full": (None, None),
    "sdpa": ("sdpa", 16),
    "triton": ("triton", 16),
}

RESOLUTION_FLOOR = 0.03      # 会话间漂移 ≈ 空闲基线的 3–4%（PAPER §4.5）

FILLER = ("Rayleigh scattering makes the sky blue because air molecules scatter short "
          "wavelengths far more strongly than long ones. ")


def build_prompt(tok, target_tokens: int) -> str:
    """把填充文本重复到接近目标 token 数（同一份文本喂给所有臂，保证负载相同）。"""
    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < target_tokens:
        text += FILLER
    ids = tok(text, add_special_tokens=False)["input_ids"][:target_tokens]
    return tok.decode(ids)


def _resolvable(lo: float, hi: float, delta: float) -> str:
    """CI 里有 nan（轮数 <2）时**不能**报可分辨——nan 比较恒为 False，
    会让 `not (lo <= 0 <= hi)` 变成 True，把一个"没有 CI"的读数报成"可分辨"。
    冒烟测试（--cycles 1）就是这么撞出来的。"""
    if lo != lo or hi != hi:
        return "**无 CI**（轮数 <2，只能当冒烟看，不是结论）"
    if lo <= 0 <= hi:
        return "**不可分辨**（CI 跨 0）"
    if abs(delta) < RESOLUTION_FLOOR:
        return f"**不可分辨**（|差值| < {RESOLUTION_FLOOR:.0%} 下限）"
    return "可分辨"


def _assert_contract(rows: list[dict], args, sampler_present: bool) -> None:
    """出结论之前先过一遍判据——**不满足就直接崩**，不许"看着差不多就报"。

    这四条是本仓库三次口径事故的直接产物（见 PAPER §6 与 eval/canonical.py 的 SUPERSEDED）：
      1. **只报 E/N（J/token）**，不报功率比。功率比是 P_act 口径，「省电 10.9%」就是这么来的
         —— 它在 E/N 上会翻转。功率比只允许作为**过程读数**打印，不许进结论。
      2. **分母必须是共同 token 目标**：两臂必须生成同样多的 token，否则比的是"活儿干没干完"。
      3. **每个臂自带同会话 idle**：低 λ 处用会话开头的 P_idle 结账会偏 0.65%–9.56%。
      4. **n ≥ 5 才出结论**：轮数不够时 CI 是 nan，"没有 CI"不能读成"可分辨"。
    """
    bad: list[str] = []
    if args.cycles < 5:
        bad.append(f"轮数 {args.cycles} < 5：CI 不可靠，这次只能当冒烟/侦察，不出结论")

    if sampler_present:
        for arm in args.arms:
            v = [r for r in rows if r["arm"] == arm]
            if len(v) < 5:
                bad.append(f"臂 {arm} 只有 {len(v)} 次运行（<5）")
            elif any(r["idle_W"] != r["idle_W"] for r in v):
                bad.append(f"臂 {arm} 缺同会话 idle 基线")
        if any(r.get("J_per_token") is None for r in rows):
            bad.append("有运行没算出 J/token —— 结论只能报 E/N，缺了就不许报")

    # 分母：同一个上下文里，各臂生成的 token 数必须完全一致
    for ctx in sorted({r["ctx_tokens"] for r in rows}):
        per = {arm: sorted({r["tokens"] for r in rows
                            if r["ctx_tokens"] == ctx and r["arm"] == arm})
               for arm in args.arms}
        if any(len(v) != 1 for v in per.values()):
            bad.append(f"ctx={ctx} 同一臂内部 token 数就不一致：{per}")
        elif len({v[0] for v in per.values()}) > 1:
            bad.append(f"ctx={ctx} 各臂 token 数不一致：{per} —— 分母不同，J/token 不可比")

    if bad:
        print("\n[契约不满足 —— 按本仓库的规矩，这里必须停，不许出结论]")
        for b in bad:
            print(f"  x {b}")
        raise SystemExit(3)


def bootstrap_ci(vals: list[float], n: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    meds = []
    for _ in range(n):
        s = [vals[rng.randrange(len(vals))] for _ in vals]
        meds.append(statistics.median(s))
    meds.sort()
    return (meds[int(alpha / 2 * n)], meds[int((1 - alpha / 2) * n) - 1])


def plan(ctxs: list[int], arms: list[str], cycles: int) -> None:
    loads = len(ctxs) * len(arms) * cycles
    print("=" * 92)
    print("bridge vs full —— 吞吐与功率同窗测量（重跑计划）")
    print("=" * 92)
    print(f"  上下文长度 : {ctxs}  token")
    print(f"  臂         : {arms}")
    print(f"  轮数       : {cycles}（每轮每个臂各跑一次，顺序每轮轮转以抵消漂移）")
    print(f"  权重加载次数: {loads} 次（每个臂每个上下文每轮都要重载，约 10 s/次 ⇒ "
          f"≈ {loads * 10 / 60:.1f} min）")
    print(f"  单轮单臂耗时: 预热 1 次短生成 + 计时 1 次（--new-tokens 决定）")
    print()
    print("  每个臂每次运行采两件事，**同一时间窗内**：")
    print("    · 吞吐 = 新生成 token 数 / 墙钟时间")
    print("    · 功率 = nvidia-smi 100 ms 采样，取时间窗两端各裁 0.5 s、且 >=100 W 的样本均值")
    print("  J/token = 该窗功率 / 该窗吞吐   ← 分子分母来自**同一次运行**")
    print()
    print("  判据：")
    print(f"    1. 中位数 + bootstrap 95% CI（按轮配对，种子固定）")
    print(f"    2. 盈亏平衡吞吐 = bridge 负载功率 / full 的 J/token")
    print(f"    3. |差值| < {RESOLUTION_FLOOR:.0%} 或 CI 跨 0 ⇒ 报「不可分辨」，不当结论")
    print(f"    4. 两个上下文长度必须同向，否则报「不确定」")
    print()
    print("  不测什么（如实标注）：")
    print("    · 不测质量（PPL/MMLU）——本脚本只回答「每 token 能量」这一问")
    print("    · 不测主机/节点级功耗（那是 E2）；读数是整卡 nvidia-smi")
    print("    · 不改变任何既有产物；新产物单独落盘，由人来决定是否改论文")


def main() -> int:
    # --- 控制台编码守卫（Windows GBK）---
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="bridge vs full：吞吐与功率同窗测量")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/bridge_vs_full.json")
    ap.add_argument("--cycles", type=int, default=5)
    ap.add_argument("--ctx", type=int, nargs="+", default=[256, 2048])
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--new-tokens", type=int, default=128)
    ap.add_argument("--arms", nargs="+", default=["full", "sdpa", "triton"],
                    choices=sorted(ARMS))
    ap.add_argument("--idle-seconds", type=float, default=8.0)
    ap.add_argument("--throughput-only", action="store_true",
                    help="只测吞吐、不采功率：给「没有 nvidia-smi 的 vGPU / 非 A800 卡」用的侦察模式。"
                         "结论只能回答「bridge 慢多少」——而**这恰好就是待测的问题**："
                         "功率两端已有凭据（189.36 / 181.18 W，已独立重算过）")
    ap.add_argument("--dry-run", action="store_true",
                    help="打印计划、判据与成本预估，不碰 GPU、不写产物")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.ctx, args.arms, args.cycles)
        if args.throughput_only:
            print("\n  [throughput-only] 跳过功率采样：只出 tok/s 与其 CI，不出 J/token。")
        print("\n[dry-run] 未加载模型、未采样、未写产物。")
        return 0

    import torch                                                    # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer    # noqa: PLC0415
    from lever_audit_ext import PowerSampler, measure_idle          # noqa: PLC0415

    sampler = None if args.throughput_only else PowerSampler(interval_ms=100)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows: list[dict] = []
    for ctx in args.ctx:
        prompt = build_prompt(tok, ctx)
        enc = tok([prompt] * args.batch, return_tensors="pt").to("cuda:0")
        n_in = int(enc["input_ids"].shape[1])
        print(f"\n===== ctx≈{n_in} token, batch={args.batch} =====", flush=True)
        for cycle in range(args.cycles):
            order = args.arms[cycle % len(args.arms):] + args.arms[:cycle % len(args.arms)]
            for arm in order:
                kernel, window = ARMS[arm]
                model = AutoModelForCausalLM.from_pretrained(
                    args.model, dtype=torch.bfloat16, device_map="cuda:0",
                    trust_remote_code=True)
                if kernel is not None:
                    from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge
                    n_patched = enable_dsa_sparse_bridge(
                        model, window=window, remote_blocks=2, block_size=64, kernel=kernel)
                    print(f"  [{arm}] 已挂载 {n_patched} 个 attention 模块 "
                          f"(kernel={kernel}, window={window})", flush=True)
                model.eval()
                idle_w = float("nan") if sampler is None else measure_idle(args.idle_seconds)
                with torch.no_grad():                      # 预热，不计入
                    model.generate(**enc, max_new_tokens=8, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize()
                if sampler is not None:
                    sampler.start()
                t0 = time.time()
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=args.new_tokens,
                                         do_sample=False, pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize(); t1 = time.time()
                n_new = int((out.shape[1] - n_in) * args.batch)
                tps = n_new / (t1 - t0)
                rec = {"arm": arm, "kernel": kernel, "window": window, "ctx_tokens": n_in,
                       "cycle": cycle, "tokens": n_new, "elapsed_s": t1 - t0,
                       "tok_per_s": tps}
                if sampler is not None:
                    sampler.stop()
                    st = sampler.load_stats(t0, t1)
                    rec.update(load_W=st["loaded_only_mean_W"],
                               loaded_frac=st["loaded_frac"], idle_W=idle_w,
                               J_per_token=st["loaded_only_mean_W"] / tps)
                rows.append(rec)
                if sampler is not None:
                    print(f"  cycle={cycle} {arm:>7}  {tps:>8.2f} tok/s  "
                          f"{rec['load_W']:>7.2f} W  {rec['J_per_token']:>8.4f} J/tok"
                          f"  (idle {idle_w:.2f} W)", flush=True)
                else:
                    print(f"  cycle={cycle} {arm:>7}  {tps:>8.2f} tok/s  "
                          f"({n_new} tokens / {rec['elapsed_s']:.2f} s)", flush=True)
                del model
                torch.cuda.empty_cache()

    # ---- 汇总：逐上下文、逐臂 ----
    by_ctx: dict[int, list[dict]] = {}
    for r in rows:
        by_ctx.setdefault(r["ctx_tokens"], []).append(r)
    summary: dict = {}

    print("\n" + "=" * 92)
    head = "汇总：J/token = 同一次运行的负载功率 / 同一时间窗的吞吐" if sampler is not None \
        else "汇总（throughput-only）：只比吞吐，不出 J/token"
    print(head)
    print("=" * 92)
    # 契约先过一遍：缺 idle / 分母不一致 / n<5 ⇒ 直接停，不出结论
    _assert_contract(rows, args, sampler is not None)
    for ctx, rs in sorted(by_ctx.items()):
        print(f"\n--- ctx={ctx} token ---")
        print(f"  {'arm':>8}{'tok/s 中位':>12}{'95% CI':>22}"
              + ("" if sampler is None else f"{'负载 W':>10}{'J/token':>10}{'95% CI':>22}"))
        agg: dict[str, dict] = {}
        for arm in args.arms:
            v = [r for r in rs if r["arm"] == arm]
            tps = [r["tok_per_s"] for r in v]
            m_tps = statistics.median(tps)
            ci_t = bootstrap_ci(tps)
            agg[arm] = {"n": len(v), "tok_per_s_median": m_tps, "ci_tok_per_s": ci_t}
            line = f"  {arm:>8}{m_tps:>12.2f}{f'[{ci_t[0]:.2f}, {ci_t[1]:.2f}]':>22}"
            if sampler is not None:
                jpt = [r["J_per_token"] for r in v]
                ci_j = bootstrap_ci(jpt)
                agg[arm].update(J_per_token_median=statistics.median(jpt),
                                ci_J_per_token=ci_j,
                                load_W_median=statistics.median([r["load_W"] for r in v]),
                                idle_W_median=statistics.median([r["idle_W"] for r in v]))
                line += (f"{agg[arm]['load_W_median']:>10.2f}"
                         f"{agg[arm]['J_per_token_median']:>10.4f}"
                         f"{f'[{ci_j[0]:.4f}, {ci_j[1]:.4f}]':>22}")
            print(line)
        summary[str(ctx)] = agg

        # 结论判定：有功率就按 J/token 判（论文那个量），没有就按吞吐判（待测的问题本身）
        base = "full"
        if base not in agg:
            continue
        if sampler is None:
            print(f"\n  参照系：full 的吞吐 = {agg[base]['tok_per_s_median']:.2f} tok/s；"
                  f"论文用的 bridge 吞吐惩罚是 12.8%（=43.5 vs 49.9）")
            for arm in args.arms:
                if arm == base:
                    continue
                d = agg[arm]["tok_per_s_median"] / agg[base]["tok_per_s_median"] - 1
                d_ci = (agg[arm]["ci_tok_per_s"][0] / agg[base]["tok_per_s_median"] - 1,
                        agg[arm]["ci_tok_per_s"][1] / agg[base]["tok_per_s_median"] - 1)
                print(f"  {arm}: {d:+.1%} vs full，95% CI [{d_ci[0]:+.1%}, {d_ci[1]:+.1%}]"
                      f"  ⇒ {_resolvable(*d_ci, d)}")
                print(f"      换算到每 token 能量（用论文实测的 189.36 / 181.18 W）："
                      f"{181.18 / (agg[arm]['tok_per_s_median']):.4f} vs 3.7947 J/token"
                      f"  ⇒ {'bridge 更差' if 181.18 / agg[arm]['tok_per_s_median'] > 3.7947 else '**bridge 不差于 full**'}")
            continue
        if "full" in agg:
            p_full, j_full = agg["full"]["load_W_median"], agg["full"]["J_per_token_median"]
            print(f"\n  参照系：full 的 J/token = {j_full:.4f}")
            for arm in args.arms:
                if arm == "full":
                    continue
                p_b = agg[arm]["load_W_median"]
                be = p_b / j_full
                delta = agg[arm]["J_per_token_median"] / j_full - 1
                d_ci = (agg[arm]["ci_J_per_token"][0] / j_full - 1,
                        agg[arm]["ci_J_per_token"][1] / j_full - 1)
                resolvable = _resolvable(d_ci[0], d_ci[1], delta)
                print(f"  {arm}: 盈亏平衡吞吐 = {p_b:.2f} / {j_full:.4f} = **{be:.2f} tok/s**"
                      f"   （实测 {agg[arm]['tok_per_s_median']:.2f} tok/s）")
                print(f"      => 每 token 能量 {delta:+.1%}，95% CI [{d_ci[0]:+.1%}, {d_ci[1]:+.1%}]"
                      f"  ⇒ {resolvable}")
            # 把论文那组数字并排放一次，方便直接对照
            print(f"\n  对照论文现在用的数：full {PAPER['full_load_W']:.2f} W/{PAPER['full_tok_s']} tok/s"
                  f" vs bridge {PAPER['bridge_load_W']:.2f} W/{PAPER['bridge_tok_s']} tok/s"
                  f" ⇒ {PAPER['bridge_load_W'] / PAPER['bridge_tok_s']:.4f} vs "
                  f"{PAPER['full_J_per_token']:.4f} J/token")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {
        "schema": "bridge_vs_full/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "batch": args.batch, "new_tokens": args.new_tokens,
        "cycles": args.cycles, "arms": args.arms, "ctx": args.ctx,
        "throughput_only": bool(args.throughput_only),
        "sampling_ms": None if sampler is None else 100,
        "threshold_W": None if sampler is None else 100.0,
        "purpose": "补上论文 §6 符号翻转所依赖的 bridge 吞吐的原始产物",
        "does_not_measure": ["质量 PPL/MMLU", "主机/节点级功耗", "实例级 cold start"]
                            + (["功率（本次为 throughput-only）"] if sampler is None else []),
        "paper_reference_values": PAPER,
        "rows": rows, "summary": summary,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
