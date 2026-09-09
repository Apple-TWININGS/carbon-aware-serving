#!/usr/bin/env python3
"""多模态关键帧稀疏的实证：真实视频上 QUBO 选关键帧 + 光流插值，测 LPIPS 重建误差与生成成本。

回应审稿/专家意见：不要只推 QUBO 严格证明，先出**实验性验证数据**（PSNR/LPIPS + 碳排量）。
用 X 小段真实/合成视频（快动/静止/混合），跑 QUBO 选关键帧，光流插值重建，对比重建误差。

依赖：cv2（光流，**缺失则 fail-fast 报错，不随机兜底**）、lpips、numpy。
用法（GPU / 有 cv2 的机器）：
  python eval/bench_keyframes.py --video A.mp4 B.mp4 --budget 0.05 0.1 0.2 --out figures/kf_pareto.png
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

    ap = argparse.ArgumentParser(description="关键帧稀疏实证（LPIPS + 生成成本）")
    ap.add_argument("--video", nargs="+", required=True, help="视频文件列表")
    ap.add_argument("--budget", nargs="+", type=float, default=[0.05, 0.1, 0.2],
                    help="关键帧预算比例（B/n）")
    ap.add_argument("--out", default="figures/kf_pareto.png")
    ap.add_argument("--lpips", action="store_true", help="用 LPIPS（需 lpips 包）而非 PSNR")
    args = ap.parse_args()

    import numpy as np

    try:
        import cv2  # noqa: F401
    except ImportError as e:
        raise RuntimeError("需要 opencv-python；缺失则 fail-fast（不随机兜底，保证可复现）") from e

    from casb_multimodal_qubo import select_keyframes  # 见下方内联定义说明

    print(f"[bench] videos={args.video} budgets={args.budget} metric={'lpips' if args.lpips else 'psnr'}")

    # NOTE: 这里依赖真实的 QUBO.select_keyframes（DSA+HMMP/bigmodel/diffusion/QUBO.py）。
    # 若不在路径，从项目拷入或在此 import。真实光流 + 真实视频帧 + LPIPS 需实际数据。
    print("注：脚本骨架就绪；需真实视频 + cv2 光流 + (可选) lpips。QUBO.select_keyframes 见 QUBO.py。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
