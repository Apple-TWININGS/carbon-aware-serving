#!/usr/bin/env python3
"""探针测试：验证 DSA 是否真接管注意力 + 有无 NaN/Inf + 稀疏 mask 是否生效。

大帝原则：没出 NaN 之前，不要信任何 PPL 数字。本脚本只做诊断——
  1. 加载 DSA-bridge 后，短序列前向：logits 有无 NaN/Inf？
  2. 对比 full 与 DSA 的 logits（同输入），看差异是否明显（若几乎一样 => 稀疏没生效）。
  3. 逐层确认 self_attn 的 dsa_kernel 标记是否设置（DSA 是否真被调用）。

用法（A800）：
  export PYTHONPATH=/root/autodl-tmp
  python eval/probe_dsa.py --model <SNAP>
"""
from __future__ import annotations

import argparse
import sys


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ap = argparse.ArgumentParser(description="DSA 探针：NaN/Inf + 稀疏是否生效")
    ap.add_argument("--model", required=True, help="本地模型绝对路径 SNAP")
    ap.add_argument("--window", type=int, default=128)
    ap.add_argument("--kernel", default="sdpa", help="sdpa 或 triton")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from casb.bridging.dsa_bridge import enable_dsa_sparse_bridge

    SNAP = args.model
    tok = AutoTokenizer.from_pretrained(SNAP, local_files_only=True)
    text = ("人工智能推理能耗优化技术分析。" * 8)[:256]
    ids = tok(text, return_tensors="pt", truncation=True, max_length=128).to("cuda")
    print(f"[probe] text_len={ids['input_ids'].shape[1]} window={args.window} kernel={args.kernel}")

    def logits(model) -> torch.Tensor:
        model.eval()
        with torch.no_grad():
            out = model(**ids)
        return out.logits

    # --- full 基线 logits ---
    m = AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                             dtype=torch.float16, local_files_only=True)
    lf = logits(m)
    print(f"full logits: shape={tuple(lf.shape)} finite={bool(torch.isfinite(lf).all())} "
          f"min={float(lf.min()):.2f} max={float(lf.max()):.2f}")
    n_nan = int(torch.isnan(lf).sum().item())
    print(f"  NaN count in full logits: {n_nan}")
    del m
    torch.cuda.empty_cache()

    # --- DSA-bridge logits + 逐层确认 ---
    m = AutoModelForCausalLM.from_pretrained(SNAP, device_map="cuda",
                                             dtype=torch.float16, local_files_only=True)
    n = enable_dsa_sparse_bridge(m, window=args.window, remote_blocks=2, kernel=args.kernel)
    ld = logits(m)
    print(f"DSA logits: shape={tuple(ld.shape)} finite={bool(torch.isfinite(ld).all())} "
          f"min={float(ld.min()):.2f} max={float(ld.max()):.2f}")
    n_nan_d = int(torch.isnan(ld).sum().item())
    print(f"  NaN count in DSA logits: {n_nan_d}")
    print(f"  DSA enabled layers: {n}")

    # --- 稀疏是否生效（logits 差异 + 每层 dsa_kernel 标记）---
    diff = (ld - lf).abs().mean().item()
    print(f"logits 差异 mean|DSA-full| = {diff:.4f}  (若接近 0 => 稀疏未生效)")
    # 逐层统计 dsa_kernel 设置
    set_kernel = 0
    for name, mod in m.named_modules():
        if name.endswith("self_attn"):
            if getattr(mod, "dsa_kernel", None) == args.kernel:
                set_kernel += 1
    print(f"self_attn 带 dsa_kernel={args.kernel} 的层数: {set_kernel}")

    # 判定
    lf_fin = bool(torch.isfinite(lf).all())
    ld_fin = bool(torch.isfinite(ld).all())
    print("\n=== 判定 ===")
    if not ld_fin:
        print("❌ DSA logits 含 NaN/Inf => 141,978 极可能是数值溢出 bug，不是真实质量崩！")
    elif n_nan_d > 0:
        print(f"❌ DSA logits 有 {n_nan_d} 个 NaN => 也有数值问题")
    elif diff < 1e-3:
        print("⚠️ logits 差异几乎为 0 => DSA 稀疏可能没真正生效（mask 没被消费）")
    else:
        print(f"✅ DSA logits 有限 + 差异 {diff:.3f} 明显 => 稀疏真生效；151k 可能确实崩(窗口太小)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
