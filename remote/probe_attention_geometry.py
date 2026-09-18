#!/usr/bin/env python3
"""几何假说的直接检验：把 CGA / SASA / HCG 的门控量在**真实 LLM 注意力**上测出来。

要回答的问题
------------
「LLM 上稀疏化不行，是因为注意力的几何结构不同」——这句话能不能被量化？
本脚本用三个库**自己的公式**，在同一个前向里同时量三件事：

1. **CGA 的熵门**（`代码资产/脑科学_连接组/CGA稀疏.py`）：
       C(A) = 1 − H(A)/log N ，门控 C > 0.85（空间）/ 0.9（时间）
   ⇒ 数出真实 LLM 注意力里有多少行**越过了这道门**。门不过 ⇒ CGA 这条路在 LLM 上
     一行都省不了（不是"效果差"，是"从未触发"）。

2. **CGA 替代式隐藏的前提**：门触发时它执行 `out = V.mean(axis=0)`——
   用**所有 value 的均值**代替注意力输出。只有当 **value 之间本身近似相等**
   时这个替代才成立。所以同时量：窗口内 V 行的平均两两余弦。
   ⇒ 若 LLM 的 V 不冗余，那么即使门触发，替代式也会破坏输出。

3. **SASA 固定窗口丢掉多少注意力质量**（`casb/bridging/dsa_blocks.build_sasa_mask`，
   实测用的是 `window=16, remote_blocks=2`）：
       数出 |i−j| 局部带之外的注意力质量占比。
   ⇒ 这是**固定 mask 的信息损失**，直接解释为什么实测 cos 只有 0.32–0.46。
   同一条分布还回答 HCG 式路由的问题：**有多少行可以整行改走便宜路径而几乎不丢质量**。

对照（来自各自仓库的产物，不在本脚本里重跑）
--------------------------------------------
- 扩散/视频侧：`temporal_sparse_gate` 依赖「相邻帧差小」的饱和性——扩散的时间轴满足，
  LLM 的 token 轴不满足（每个 token 都是新信息）。
- HCG（LLM 侧的**反例**）：学习出来的 token 级路由，README 报 47% FLOPs / 4.6×——
  但它的机制是**把 token 送到线性注意力路径（改变复杂度类）**，不是给二次注意力打 mask。

用法
----
    python remote/probe_attention_geometry.py --dry-run
    python remote/probe_attention_geometry.py --n-tokens 512 \
        --out /root/autodl-tmp/lever_audit/attention_geometry.json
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

CGA_THR_SPATIAL = 0.85      # CGA稀疏.py 的默认
CGA_THR_TEMPORAL = 0.90
SASA_WINDOW = 16            # 实测 bridge 用的 window
SASA_REMOTE_BLOCKS = 2

PROMPT = ("You are writing a technical reference. Explain, in order: why Rayleigh "
          "scattering makes the sky blue; how a transistor amplifies; what Amdahl's law "
          "says about parallel speedup; why the 2008 crisis spread through repo markets; "
          "the difference between TCP and UDP; how a hash table resizes; what a gradient "
          "checkpoint trades away. Be concrete and use short sentences. ")

#: 重复填充到目标 token 数——**序列太短时这个探针没有意义**：
#: window=16 在 80 个 token 上覆盖了很大一块，量出来的窗外质量会失真。
FILLER = PROMPT


def build_ids(tok, target: int):
    text = FILLER
    while len(tok(text, add_special_tokens=False)["input_ids"]) < target:
        text += FILLER
    ids = tok(text, add_special_tokens=False)["input_ids"][:target]
    return tok.decode(ids)


def plan(n_tokens: int) -> None:
    print("=" * 92)
    print("几何假说检验：CGA 熵门 / value 冗余 / SASA 窗外质量（真实 LLM 注意力）")
    print("=" * 92)
    print(f"  序列长度≈{n_tokens} token（attention 矩阵 N²，长度越大越吃显存）")
    print(f"  CGA 门控阈值：空间 {CGA_THR_SPATIAL} / 时间 {CGA_THR_TEMPORAL}（照 CGA稀疏.py 默认）")
    print(f"  SASA 窗口：window={SASA_WINDOW}, remote_blocks={SASA_REMOTE_BLOCKS}"
          f"（照实测那次的配置）")
    print()
    print("  同时量三件事，逐层逐头：")
    print("    1. C(A) = 1 - H(A)/log N 的分布，以及越过 0.85 / 0.90 的**行占比**")
    print("    2. 窗口内 V 行的平均两两余弦（CGA 替代式 out=V.mean() 的前提）")
    print("    3. |i-j| 局部带之外的注意力质量占比（SASA 固定 mask 的信息损失）")
    print()
    print("  不测什么：不重跑扩散/视频侧的对照（用各自仓库的产物）；不测功率。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="几何假说检验（CGA/SASA 公式 + 真实 LLM 注意力）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-1.5B-Instruct",
                    help="默认用 1.5B：只为拿 attention 分布，不需要 7B（省时间、省显存）")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/attention_geometry.json")
    ap.add_argument("--n-tokens", type=int, default=512)
    ap.add_argument("--max-layers", type=int, default=8, help="抽样层数（够看分布，省显存）")
    ap.add_argument("--max-rows", type=int, default=128, help="每层抽样的 query 行数")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.n_tokens)
        print("\n[dry-run] 未加载模型、未前向、未写产物。")
        return 0

    import torch                                            # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer   # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # ⚠️ 必须 bfloat16：fp16 + eager 注意力在 Qwen2.5 上后层会溢出成 NaN，
    # 于是"命中率 0%"是假的（NaN 比较恒为 False）。第一版就是这么骗过自己的。
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True,
        attn_implementation="eager")            # eager 才会返回 attention 权重
    model.eval()

    prompt = build_ids(tok, args.n_tokens)
    # ⚠️ 必须取 ["input_ids"]：BatchEncoding.to() 返回的仍是 BatchEncoding，
    # 直接 .shape 会 AttributeError（本地无 GPU，dry-run 覆盖不到这条路径，踩过一次）。
    ids = tok(prompt, return_tensors="pt")["input_ids"].to("cuda:0")
    n = int(ids.shape[1])
    captured: dict[int, torch.Tensor] = {}

    def hook_v(li):
        def fn(mod, inp, out):
            captured[li] = out.detach()          # (B, N, H*D)
        return fn

    for li, blk in enumerate(model.model.layers[:args.max_layers]):
        blk.self_attn.v_proj.register_forward_hook(hook_v(li))

    t0 = time.time()
    with torch.no_grad():
        out = model(ids, output_attentions=True)
    print(f"[model] {args.model}  n={n}  forward {time.time() - t0:.1f}s  "
          f"层数={len(out.attentions)}", flush=True)

    pos = torch.arange(n, device="cuda:0")
    band = (pos[:, None] - pos[None, :]).abs() <= SASA_WINDOW      # (N,N) bool

    rows = []
    print(f"\n{'layer':>6}{'C 中位':>10}{'C>0.85':>10}{'C>0.90':>10}"
          f"{'窗外质量':>10}{'V 窗内余弦':>12}{'NaN行':>8}")
    for li in range(min(args.max_layers, len(out.attentions))):
        A = out.attentions[li][0].float()                     # (H, N, N)
        H, N, _ = A.shape
        idx = torch.linspace(0, N - 1, min(args.max_rows, N)).long().to(A.device)
        a = A[:, idx, :]                                      # (H, r, N)
        row_sum = a.sum(-1, keepdim=True)
        # ⚠️ keepdim=True 会给出 (H, r, 1)；直接拿它当掩码去索引 (H, r) 的张量会
        #    "too many indices for tensor of dimension 2"。这里压掉最后一维。
        bad = (~torch.isfinite(row_sum) | (row_sum <= 0)).squeeze(-1)   # (H, r)
        nan_frac = float(bad.float().mean())
        p = a / row_sum.clamp_min(1e-9)
        p = torch.nan_to_num(p, nan=0.0)                      # 坏行按 0 处理，但上面已记账
        ent = -(p * (p + 1e-8).log()).sum(-1)                 # (H, r)
        C = (1.0 - ent / max(float(torch.log(torch.tensor(float(N)))), 1e-9)).clamp(0, 1)
        good = ~bad
        if not bool(good.any()):
            print(f"{li:>6}{'全部 NaN':>10}{'—':>10}{'—':>10}{'—':>10}{'—':>12}"
                  f"{nan_frac:>8.2f}")
            rows.append({"layer": li, "nan_frac": nan_frac, "usable": False})
            continue
        Cg = C[good]
        c_med = float(Cg.median())
        f85 = float((Cg > CGA_THR_SPATIAL).float().mean())
        f90 = float((Cg > CGA_THR_TEMPORAL).float().mean())
        # SASA 窗外质量（只在可用行上算）
        b = band[idx, :]                                      # (r, N)
        inside = (p * b).sum(-1)[good]
        out_mass = float((1.0 - inside).mean())
        # CGA 替代式的前提：窗口内 V 行是否近似相等
        v = captured.get(li)
        if v is not None:
            vh = v[0].view(N, -1)
            j = torch.arange(N, device=v.device)
            near = (j[:, None] - j[None, :]).abs() <= SASA_WINDOW
            vn = torch.nn.functional.normalize(vh.float(), dim=-1)
            sim = vn @ vn.t()
            pair = sim[near & ~torch.eye(N, dtype=torch.bool, device=v.device)]
            v_cos = float(pair.mean())
        else:
            v_cos = float("nan")
        rows.append({"layer": li, "nan_frac": nan_frac, "usable": True, "C_median": c_med,
                     "frac_C_gt_085": f85, "frac_C_gt_090": f90,
                     "out_of_window_mass": out_mass, "v_cos_within_window": v_cos})
        print(f"{li:>6}{c_med:>10.4f}{f85:>10.4f}{f90:>10.4f}{out_mass:>10.4f}{v_cos:>12.4f}"
              f"{nan_frac:>8.2f}", flush=True)

    good_rows = [r for r in rows if r.get("usable")]
    assert good_rows, (
        "所有层都是 NaN —— 本次测量无效（先查 dtype/attn 实现），不许把空结果当结论")
    agg = {k: statistics.fmean([r[k] for r in good_rows])
           for k in ("C_median", "frac_C_gt_085", "frac_C_gt_090",
                     "out_of_window_mass", "v_cos_within_window")}
    agg["usable_layers"] = len(good_rows)
    agg["nan_frac_mean"] = statistics.fmean([r["nan_frac"] for r in rows])
    print("\n[汇总] " + "  ".join(f"{k}={v:.4f}" for k, v in agg.items()))
    print(f"""
判读（照各库自己的公式）：
  · CGA 门：真实 LLM 注意力有 **{agg['frac_C_gt_085']:.1%}** 的行越过 0.85
    ⇒ 门几乎不触发的话，CGA 在 LLM 上不是"效果差"，而是**从未生效**。
  · CGA 替代式前提：窗口内 V 行平均余弦 **{agg['v_cos_within_window']:.3f}**
    ⇒ 越接近 1 才越能用"全部 value 的均值"顶替注意力输出；LLM 的 V 若不冗余，
      门即使触发也会破坏输出。
  · SASA 固定 mask：window={SASA_WINDOW} 之外仍占 **{agg['out_of_window_mass']:.1%}** 的注意力质量
    ⇒ 这部分是被**丢掉**的信息（固定 mask 不看内容，必然丢），与实测 cos 0.32–0.46 同向。""")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({
        "schema": "attention_geometry/1",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": args.model, "n_tokens": n, "layers_sampled": len(rows),
        "rows_sampled_per_layer": args.max_rows,
        "constants": {"cga_thr_spatial": CGA_THR_SPATIAL, "cga_thr_temporal": CGA_THR_TEMPORAL,
                      "sasa_window": SASA_WINDOW, "sasa_remote_blocks": SASA_REMOTE_BLOCKS},
        "purpose": "把「LLM 与扩散的 attention 几何不同」这句话量化：门控触发率 / 替代式前提 / 固定窗口的信息损失",
        "does_not_measure": ["扩散侧（用其仓库产物）", "功率", "生成质量"],
        "per_layer": rows, "aggregate": agg,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
