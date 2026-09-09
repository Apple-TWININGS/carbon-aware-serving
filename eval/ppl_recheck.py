#!/usr/bin/env python3
"""扫 DSA 稀疏 window → "稀疏度 vs PPL 质量" 曲线（找省电+质量甜点）。

关键：`use_cache=False`（每段文本独立前向，Nk=Nq 恒定，避免 KV cache 累积导致的
Nk 异常增长触发有 bug 的稀疏分支）。PPL 评测不需要 KV cache。

用法（A800）：
  python eval/ppl_recheck.py --model <SNAP> --data <wiki.parquet> --windows 128,256,512,1024,4096
"""
from __future__ import annotations

import argparse
import math
import sys


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="扫 DSA window 的 PPL 曲线")
    ap.add_argument("--model", required=True, help="本地模型绝对路径 SNAP")
    ap.add_argument("--data", required=True, help="wikitext-103 test parquet")
    ap.add_argument("--n", type=int, default=30, help="评测文本数")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--windows", default="128,256,512,1024,4096",
                    help="逗号分隔的 window 列表")
    ap.add_argument("--remote-blocks", type=int, default=2)
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge

    SNAP = args.model
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ds = load_dataset("parquet", data_files=args.data, split="train")
    texts = [t for t in ds["text"] if t.strip()][: args.n]

    def compute_ppl(model, texts, max_len=args.max_len) -> float:
        model.eval()
        tnll = 0.0
        ttok = 0
        with torch.no_grad():
            for text in texts:
                if not text.strip():
                    continue
                ids = tok(text, return_tensors="pt", truncation=True, max_length=max_len)
                input_ids = ids["input_ids"].to("cuda")
                outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                loss = outputs.loss
                if loss is None:
                    continue
                ttok += input_ids.shape[1]
                tnll += loss.item() * input_ids.shape[1]
        return math.exp(tnll / ttok) if ttok > 0 else float("nan")

    print(f"=== full (max_len={args.max_len}) ===")
    m = AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                             dtype=torch.float16, local_files_only=True)
    pf = compute_ppl(m, texts)
    print(f"full PPL={pf:.4f}")
    del m
    torch.cuda.empty_cache()

    print(f"=== DSA 稀疏扫 window (max_len={args.max_len}) ===")
    for w in [int(x) for x in args.windows.split(",") if x.strip()]:
        m = AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                                 dtype=torch.float16, local_files_only=True)
        enable_dsa_sparse_bridge(m, window=w, remote_blocks=args.remote_blocks, kernel="sdpa")
        pb = compute_ppl(m, texts)
        ratio = pb / pf if (pb == pb and pf == pf) else float("nan")
        print(f"window={w:5d}: DSA PPL={pb:.4f} ratio={ratio:.3f}x")
        del m
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
