#!/usr/bin/env python3
"""bridge 的**质量轴**：同一个模型，只改 window，看输出与 full 偏离多少。

为什么需要这个实验
------------------
`measure_bridge_vs_full.py` 只回答了「每 token 能量」，`probe_bridge_overhead.py` 只回答了
「开销在哪一环」。两件事都知道之后，论文还缺一条：**在哪个 window 上 bridge 不再改变模型行为？**

缺了它，结论就只能写成「bridge 更差」；有了它才能写成
「**保真与省电两个区间不重叠**」——前者是可争论的判断，后者是可测量的陈述。

为什么不用 PPL
--------------
PPL 需要语料（本机没有 wikitext、也不下载）。本脚本改用**自包含的模型级保真度**：
同一组固定 prompt，逐位置比较 bridge 与 full 的 next-token 分布 ——

    top1_agree  贪心解码的下一 token 一致率（最直观：模型还写不写同一句话）
    KL(full‖bridge)  分布层面的偏离（不只看 top-1）
    cos(logits)      与 dit_swap.py 里同一个度量，便于与既有材料对齐

内建对照：`_sasa_bool` 在 `Nk <= window` 时返回全 True（实现自己退化成 full），
所以 **window >= 序列长那一档必须与 full 逐位一致**——若不一致，是补丁本身的问题，
而不是稀疏的代价。这一档就是本次实验的假守卫探针。

用法
----
    python remote/probe_bridge_fidelity.py --dry-run
    python remote/probe_bridge_fidelity.py --windows 16 256 1024 4096 \
        --out /root/autodl-tmp/lever_audit/bridge_fidelity.json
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

#: 自包含的固定 prompt（不需要外部语料；同一份喂给每一档，负载完全相同）
PROMPTS = [
    "Explain why the sky is blue in three sentences.",
    "Summarize the causes of the 2008 financial crisis.",
    "Write a Python function that reverses a linked list.",
    "What is the difference between TCP and UDP?",
    "Describe how a transistor works.",
    "Translate 'the carbon-aware scheduler defers work to cleaner hours' into Chinese.",
    "List three failure modes of sparse attention.",
    "Explain Amdahl's law and give a concrete example.",
]


def plan(windows: list[int], new_tokens: int) -> None:
    print("=" * 92)
    print("bridge 质量轴：只改 window，看输出与 full 偏离多少（自包含，不需语料）")
    print("=" * 92)
    print(f"  prompt 数 : {len(PROMPTS)}（固定，逐档相同）")
    print(f"  生成     : {new_tokens} token / prompt，贪心（do_sample=False）")
    print(f"  window 档 : {windows}   ← 最大那一档 >= 序列长时实现应退化成 full（内建对照）")
    print()
    print("  指标（每档对 full 算）：top1_agree / KL(full||bridge) / cos(logits)")
    print("  同时在同一次运行里记 tok/s —— 质量与速度**同一个会话**，不跨会话比。")
    print()
    print("  不测什么：不出 PPL（无语料）；不测功率；不改任何既有产物。")


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    ap = argparse.ArgumentParser(description="bridge 质量轴（模型级保真度）")
    ap.add_argument("--model", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="/root/autodl-tmp/lever_audit/bridge_fidelity.json")
    ap.add_argument("--windows", type=int, nargs="+", default=[16, 256, 1024, 4096])
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--kernel", default="triton", choices=["triton", "sdpa"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        plan(args.windows, args.new_tokens)
        print("\n[dry-run] 未加载模型、未生成、未写产物。")
        return 0

    import torch                                                    # noqa: PLC0415
    import torch.nn.functional as F                                 # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer    # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def run_arm(window: int | None) -> dict:
        """window=None 表示 full（不挂 bridge）。返回逐位置的 logits 与吞吐。"""
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
        if window is not None:
            from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge
            n = enable_dsa_sparse_bridge(model, window=window, remote_blocks=2,
                                        block_size=64, kernel=args.kernel)
        model.eval()
        plogits, n_new, t0 = [], 0, None
        for i, p in enumerate(PROMPTS):
            enc = tok([p], return_tensors="pt", padding=True).to("cuda:0")
            n_in = int(enc["input_ids"].shape[1])
            with torch.no_grad():
                out = model(**enc, use_cache=True)              # 预热
                if i == 0:
                    torch.cuda.synchronize(); t0 = time.time()
                gen = model.generate(**enc, max_new_tokens=args.new_tokens,
                                     do_sample=False, pad_token_id=tok.pad_token_id,
                                     output_scores=True, return_dict_in_generate=True)
            plogits.append(torch.stack([s.float() for s in gen.scores], 0).cpu())
            n_new += int(gen.sequences.shape[1] - n_in)
        torch.cuda.synchronize(); t1 = time.time()
        del model
        torch.cuda.empty_cache()
        return {"logits": plogits, "tok_per_s": n_new / (t1 - t0),
                "n_tokens": n_new, "patched": window is not None, "window": window}

    print("\n[full] 基线…", flush=True)
    base = run_arm(None)
    print(f"  full: {base['tok_per_s']:.2f} tok/s（{base['n_tokens']} token）", flush=True)

    rows = []
    print(f"\n{'window':>8}{'tok/s':>10}{'top1一致':>11}{'KL(full||b)':>14}{'cos':>9}   判读")
    for w in args.windows:
        r = run_arm(w)
        agrees, kls, coss = [], [], []
        for lb, lr in zip(base["logits"], r["logits"]):
            pb, pr = F.softmax(lb, -1), F.softmax(lr, -1)
            agrees.append(float((lb.argmax(-1) == lr.argmax(-1)).float().mean()))
            kls.append(float((pb * (pb.clamp_min(1e-9).log()
                                   - pr.clamp_min(1e-9).log())).sum(-1).mean()))
            coss.append(float(F.cosine_similarity(lb.reshape(-1), lr.reshape(-1), dim=0)))
        top1, kl, cos = (statistics.fmean(agrees), statistics.fmean(kls),
                         statistics.fmean(coss))
        # 内建对照：window >= 序列长 ⇒ 实现退化成 full ⇒ 应逐位一致
        is_control = all(int(lb.shape[1]) <= w for lb in base["logits"])
        verdict = ("对照档（window>=N，应=full）→ " + ("✅ 逐位一致" if top1 == 1.0
                                               else "❌ 不一致：补丁本身有问题")
                   if is_control else
                   ("输出与 full 相同" if top1 == 1.0 else f"偏离 full（top-1 差 {1 - top1:.1%}）"))
        rows.append({"window": w, "tok_per_s": r["tok_per_s"], "top1_agree": top1,
                     "kl_full_vs_bridge": kl, "cos_logits": cos,
                     "is_control": is_control, "verdict": verdict})
        print(f"{w:>8}{r['tok_per_s']:>10.2f}{top1:>11.4f}{kl:>14.5f}{cos:>9.5f}   {verdict}",
              flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": "bridge_fidelity/1",
           "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "model": args.model, "kernel": args.kernel, "new_tokens": args.new_tokens,
           "n_prompts": len(PROMPTS), "windows": args.windows,
           "full": {"tok_per_s": base["tok_per_s"], "n_tokens": base["n_tokens"]},
           "purpose": "补上 bridge 的质量轴：哪个 window 上输出不再改变",
           "does_not_measure": ["PPL（无语料）", "功率", "多轮长对话"],
           "rows": rows}
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n[out] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
