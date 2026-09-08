#!/usr/bin/env python3
"""真实质量评测 runner：Full Attention vs Semantic Bridge（滑动窗 + H2O heavy-hitter）。

在 A800 真机运行。产出真实的质量损失数字，用来替换论文里"合成锚点"的 PPL/MMLU/GSM8K。

真实性/诚实边界（重要，别被假数字骗）：
  - `--mode full`：**完整**的 PPL 评测，可复现、真实。
  - `--mode bridge`：需要**真正接入 H2O + 滑动窗**的 attention 实现。本 runner 目前
    **不会**静默地"假装"跑了 bridge（那会得到和 full 一样的假 PPL，正是论文幻觉的根源）。
    若未接入真实 H2O，`--mode bridge` 会**明确报错并给出指引**，而不是输出假结果。
  - MMLU/GSM8K：必须用 lm-evaluation-harness（真实 few-shot），本脚本不伪造分数。

H2O/滑窗真机接入指引（A800）：
  HuggingFace 不支持开箱即用的 H2O；需要给 attention 层注入自定义 cache/attention mask。
  可参考 https://github.com/FasterDecoding/H2O 的 transformers 集成，或用
  transformers 的 `sliding_window` + 自定义 heavy-hitter block mask。
  接入后把 `_bridge_kv` 从这个文件导出并接入 `_ppl` 即可得到真实 bridge PPL。

用法（A800）：
  # 真实 full PPL（可立即跑）
  python eval/run_quality_bench.py --model Qwen/Qwen2-7B-Instruct --mode full --subset 200

  # 真实 MMLU/GSM8K（lm-eval）
  lm_eval --model hf --model_args pretrained=Qwen/Qwen2-7B-Instruct --tasks mmlu,gsm8k --batch_size 8
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# H2O 集成开关：若你已把真实 H2O/滑窗 attention 接入，设为 True 并实现 _bridge_kv。
_H2O_IMPLEMENTED = False


def _ppl_full(model, tokenizer, texts) -> tuple[float, int]:
    """Full attention 的困惑度（真实可复现）。"""
    import math

    import torch

    total_nll = 0.0
    total_tok = 0
    model.eval()
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
            out = model(**enc, labels=enc["input_ids"].clone())
            seq_len = enc["input_ids"].shape[-1]
            total_nll += out.loss.item() * seq_len
            total_tok += seq_len
    return math.exp(total_nll / total_tok), total_tok


def _ppl_bridge(model, tokenizer, texts, **attn_kw) -> tuple[float, int]:
    """Semantic Bridge（H2O + 滑窗）的困惑度。

    需真实接入 H2O attention；否则明确报错，绝不输出假 PPL。
    """
    if not _H2O_IMPLEMENTED:
        raise NotImplementedError(
            "bridge 模式需要真实接入 H2O + 滑窗 attention（见文件头'真机接入指引'）。\n"
            "为避免产出与 full 相同的假 PPL（论文幻觉的根源），此脚本拒绝输出未接入的 bridge 结果。\n"
            "请先实现 _bridge_kv（H2O/滑窗 KV 选择 + attention mask），再把 _H2O_IMPLEMENTED 设为 True。"
        )
    # 接入后在此调用 _bridge_kv 驱动模型；这是真机路径，需 GPU 验证。
    raise NotImplementedError("H2O 集成未完成，无法输出真实 bridge PPL。")


def _mmlu_gsm8k_help(model: str) -> None:
    print(
        "\nMMLU / GSM8K 真实评测请用 lm-evaluation-harness：\n"
        "  pip install lm-eval\n"
        "  lm_eval --model hf --model_args pretrained=" + model + " --tasks mmlu,gsm8k --batch_size 8\n"
        "（真实 few-shot 分数；本脚本不伪造。）"
    )


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="真实质量评测：Full vs Semantic Bridge")
    ap.add_argument("--model", default="Qwen/Qwen2-7B-Instruct")
    ap.add_argument("--mode", required=True, choices=["full", "bridge"])
    ap.add_argument("--k_h2o", type=int, default=512, help="bridge 保留的 heavy-hitter 数")
    ap.add_argument("--window", type=int, default=2048, help="bridge 滑动窗大小")
    ap.add_argument("--subset", type=int, default=100, help="评测文本条数")
    ap.add_argument("--out", default=None, help="输出 JSON 路径")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-load", action="store_true", help="仅打印指引/校验 H2O 开关（环境自检）")
    args = ap.parse_args()

    if args.mode == "bridge" and not _H2O_IMPLEMENTED:
        print("⚠️ bridge 模式未接入真实 H2O/滑窗 attention。为避免假 PPL，本 runner 拒绝输出。")
        _mmlu_gsm8k_help(args.model)
        return 1

    if args.skip_load:
        print(f"[self-check] mode={args.mode} H2O_IMPLEMENTED={_H2O_IMPLEMENTED}")
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = args.device
    print(f"加载 {args.model} 到 {dev} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype="auto", device_map=dev, trust_remote_code=True)

    print("加载评测文本（wikitext-103-raw-v1）...", flush=True)
    try:
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
        texts = [t for t in ds["text"] if t.strip()][: args.subset]
    except Exception as exc:  # noqa: BLE001
        print(f"⚠️ 数据集加载失败（{exc}），用示例文本兜底", file=sys.stderr)
        texts = ["The quick brown fox jumps over the lazy dog."] * args.subset

    print(f"评测 {args.mode} 模式（{len(texts)} 文本）...", flush=True)
    if args.mode == "full":
        ppl, ntok = _ppl_full(model, tok, texts)
    else:
        ppl, ntok = _ppl_bridge(model, tok, texts, k_h2o=args.k_h2o, window=args.window, sink=4)

    result = {
        "model": args.model, "mode": args.mode,
        "k_h2o": args.k_h2o, "window": args.window, "subset": len(texts),
        "ppl": round(ppl, 4), "n_tokens": ntok,
        "note": "PPL 为真实值；MMLU/GSM8K 用 lm-evaluation-harness 补齐（见 runner 说明）",
    }
    print(f"  mode={args.mode}  PPL={ppl:.4f}  ({ntok} tokens)", flush=True)

    out = args.out or f"data/eval/quality_{args.model.replace('/','_')}_{args.mode}.json"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"[write] {out}", flush=True)
    _mmlu_gsm8k_help(args.model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
