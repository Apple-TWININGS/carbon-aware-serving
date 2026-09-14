"""只读探测 AutoDL 有哪些实例相关端点可用（不执行任何变更操作）。

背景：Pro API 的 list 返回 0 个实例，说明当前这台可能是**普通容器实例**，
不在 Pro API 管理范围内。本脚本探测若干候选端点，判断是否存在非 Pro 的实例 API。

全部为只读调用（list / status / snapshot 类），**不调用 power_off / power_on / release**。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from scripts.autodl_api import call  # noqa: E402

CANDIDATES = [
    ("POST", "/api/v1/dev/instance/pro/list", {"page_index": 1, "page_size": 50}),
    ("POST", "/api/v1/dev/instance/list", {"page_index": 1, "page_size": 50}),
    ("POST", "/api/v1/dev/instance/all", {}),
    ("POST", "/api/v1/dev/machine/instance/list", {"page_index": 1, "page_size": 50}),
    ("POST", "/api/v1/dev/wallet/balance", {}),
    ("POST", "/api/v1/dev/instance/pro/image/private/list",
     {"page_index": 1, "page_size": 5}),
]


def main() -> int:
    for method, path, body in CANDIDATES:
        r = call(path, body, method=method)
        code = r.get("code", "?")
        msg = (r.get("msg") or "")[:90]
        extra = ""
        if code == "Success":
            d = r.get("data")
            if isinstance(d, dict) and "result_total" in d:
                extra = f"  result_total={d['result_total']}"
            elif isinstance(d, dict) and "assets" in d:
                extra = f"  assets={d['assets']}"
            elif isinstance(d, dict) and "list" in d:
                extra = f"  list_len={len(d['list'])}"
            else:
                extra = f"  data={str(d)[:80]}"
        print(f"  {method:<5}{path:<48}{code:<18}{msg}{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
