#!/usr/bin/env python3
"""重测 DSA-bridge 的 PPL（消除基线不一致，回应 141,978 是否真实的质疑）。

关键点：full 与 DSA-bridge 用**完全相同的评测协议**——
  - 同一模型（Qwen2-7B 绝对路径）
  - 同一 wikitext-103 语料（本地 parquet，同一批文本）
  - 同一前向 `model(**ids, labels=...)` + 同一 loss 累加方式
这样测出的 full-vs-bridge PPL 差才可信（避免之前 full 用 parquet、bridge 用手写循环的差异）。

用法（A800）：
  python eval/ppl_recheck.py --model <SNAP> --data /root/autodl-tmp/wikitext/wikitext-103-raw-v1/test-00000-of-00001.parquet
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

    ap = argparse.ArgumentParser(description="重测 DSA-bridge PPL（同一协议 full vs bridge）")
    ap.add_argument("--model", required=True, help="本地模型绝对路径 SNAP")
    ap.add_argument("--data", required=True, help="wikitext-103 test parquet")
    ap.add_argument("--n", type=int, default=100, help="评测文本数")
    ap.add_argument("--window", type=int, default=128, help="DSA window（越大越接近 full）")
    ap.add_argument("--kernel", default="sdpa", help="sdpa 或 triton")
    args = ap.parse_args()

    import torch
    from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    SNAP = args.model
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    ds = load_dataset("parquet", data_files=args.data, split="train")
    texts = [t for t in ds["text"] if t.strip()][: args.n]
    print(f"[recheck] n={len(texts)} window={args.window} kernel={args.kernel}")

    def compute_ppl(model_fn, texts, max_len=256):
        """每个文本单独加载模型，避免状态污染"""
        total_loss = 0.0
        total_tokens = 0
        
        for text in texts:
            if not text.strip():
                continue
                
            # 每个文本重新加载模型
            model = model_fn()
            model.eval()
            
            with torch.no_grad():
                inputs = tok(text, return_tensors='pt', truncation=True, max_length=max_len)
                input_ids = inputs['input_ids'].to('cuda')
                outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                loss = outputs.loss
                if loss is not None:
                    n_tokens = input_ids.shape[1]
                    total_loss += loss.item() * n_tokens
                    total_tokens += n_tokens
            
            del model
            torch.cuda.empty_cache()
        
        return math.exp(total_loss / total_tokens) if total_tokens > 0 else float('nan')

    # 1) full 基线（同一协议）
    print("=== full (same protocol) ===")
    def load_full():
        return AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                                     dtype=torch.float16, local_files_only=True)
    p_full = compute_ppl(load_full, texts)
    print(f"full PPL = {p_full:.4f}")

    # 2) DSA-bridge（同一协议；先 full 后 bridge 确保基线一致）
    print(f"=== DSA-bridge (window={args.window}, {args.kernel}) ===")
    def load_dsa():
        model = AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                                     dtype=torch.float16, local_files_only=True)
        enable_dsa_sparse_bridge(model, window=args.window, remote_blocks=2, kernel=args.kernel)
        return model
    p_bridge = compute_ppl(load_dsa, texts)
    print(f"DSA-bridge PPL = {p_bridge:.4f}")

    print("\n=== 结果 ===")
    print(f"full PPL        = {p_full:.4f}")
    print(f"DSA-bridge PPL  = {p_bridge:.4f}")
    if p_full == p_full and p_bridge == p_bridge:
        print(f"ratio = {p_bridge / p_full:.2f}x  (full baseline 100%)")
    else:
        print("⚠️ 存在 NaN，需查原因（可能 DSA 数值/对齐问题，非真实 PPL）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())