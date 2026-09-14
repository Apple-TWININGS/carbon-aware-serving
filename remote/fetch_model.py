#!/usr/bin/env python3
"""把基准模型抓到远端本地目录（幂等）。

为什么需要它
------------
本仓库全部实测都用 **Qwen2.5-7B-Instruct**。老 A800 实例上只有 CASB 时代的
**Qwen2-7B-Instruct**（HF 缓存的 15 GB 快照），两者不可混用：换了模型，
Δe 与吞吐都不再与已有的杠杆表可比。

AutoDL 容器内直连 HuggingFace 常常不通，但 `hf-mirror.com` 通常可达；
脚本在 import 之前就设好 `HF_ENDPOINT`，避免 hub 库把它当默认端点忽略。

用法
----
    python scripts/remote_run.py remote/fetch_model.py /root/autodl-tmp/lever_audit \\
        -- --repo Qwen/Qwen2.5-7B-Instruct \\
           --dest /root/autodl-tmp/models/Qwen2.5-7B-Instruct

幂等：目标目录里已有 `config.json` 且分片权重齐全时直接跳过（不重下 15 GB）。
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

# ⚠️ 必须在 import huggingface_hub 之前设，否则镜像端点不会被采用
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")


def looks_complete(dest: Path) -> tuple[bool, str]:
    """判断目标目录是否已是完整快照。"""
    if not (dest / "config.json").exists():
        return False, "缺 config.json"
    idx = dest / "model.safetensors.index.json"
    if idx.exists():
        import json

        try:
            weight_map = json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
        except Exception as e:  # noqa: BLE001
            return False, f"index 解析失败：{e}"
        missing = sorted({shard for shard in weight_map.values()
                          if not (dest / shard).exists()})
        if missing:
            return False, f"缺 {len(missing)} 个分片（如 {missing[0]}）"
        return True, f"完整（{len(set(weight_map.values()))} 个分片）"
    # 单文件权重
    cands = list(dest.glob("*.safetensors")) + list(dest.glob("*.bin"))
    if cands:
        biggest = max(c.stat().st_size for c in cands)
        if biggest > 1 << 30:                      # > 1 GB 视为权重到位
            return True, f"完整（单文件 {biggest / 2**30:.1f} GiB）"
        return False, f"权重文件过小（{biggest / 2**20:.0f} MiB）"
    return False, "没有任何权重文件"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--dest", default="/root/autodl-tmp/models/Qwen2.5-7B-Instruct")
    ap.add_argument("--endpoint", default=os.environ["HF_ENDPOINT"])
    ap.add_argument("--force", action="store_true", help="即使看起来完整也重下")
    args = ap.parse_args()

    os.environ["HF_ENDPOINT"] = args.endpoint
    dest = Path(args.dest)

    print(f"[endpoint] {args.endpoint}")
    print(f"[dest    ] {dest}")

    ok, why = looks_complete(dest) if dest.exists() else (False, "目录不存在")
    if ok and not args.force:
        print(f"[skip] 目标已完整：{why}——不重下（--force 可强制）")
        return 0
    print(f"[fetch] 需要下载：{why}")

    st = shutil.disk_usage(dest.parent if dest.parent.exists() else Path("/"))
    print(f"[disk  ] 可用 {st.free / 2**30:.1f} GiB")

    dest.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:  # noqa: BLE001
        print(f"[fatal] 无法 import huggingface_hub：{e}")
        print("        可先 pip install -U huggingface_hub，或用 huggingface-cli download")
        return 3

    try:
        path = snapshot_download(
            repo_id=args.repo,
            local_dir=str(dest),
            # 只要推理需要的东西，不拉 TF/Flax 权重与训练产物
            allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model",
                            "tokenizer*", "vocab*", "merges*", "*.py"],
            max_workers=4,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[fatal] 下载失败：{type(e).__name__}: {e}")
        print("        若为网络问题：确认 hf-mirror.com 可达，或换 --endpoint")
        return 4

    dt = time.time() - t0
    ok2, why2 = looks_complete(Path(path))
    size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"[done ] {path}")
    print(f"        用时 {dt / 60:.1f} min，{size / 2**30:.2f} GiB，校验：{why2}")
    print(f"        论文口径的模型路径应指向：{path}")
    return 0 if ok2 else 5


if __name__ == "__main__":
    raise SystemExit(main())
