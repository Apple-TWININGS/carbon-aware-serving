"""AutoDL 容器实例 Pro API 的最小客户端。

凭据走环境变量 **AUTODL_TOKEN**，绝不写入文件或提交。
参考：https://api.autodl.com/docs/instance_pro_api/

用法
----
    python scripts/autodl_api.py list          # 列出实例（只读）
    python scripts/autodl_api.py status <uuid> # 查状态（只读）
    python scripts/autodl_api.py off  <uuid>   # 关机（会中断实例！）
    python scripts/autodl_api.py on   <uuid> [--command "..."]  # 开机

注意：Pro API 需要账号完成个人实名认证或企业认证。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

HOST = "https://api.autodl.com"


def call(path: str, body: dict | None = None, method: str = "POST",
         timeout: int = 30) -> dict:
    token = os.environ.get("AUTODL_TOKEN")
    if not token:
        raise SystemExit("缺少环境变量 AUTODL_TOKEN")
    url = f"{HOST}{path}"
    data = json.dumps(body or {}).encode() if body is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Authorization": token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"code": f"HTTP{e.code}", "msg": e.read().decode()[:300]}
    except Exception as e:  # noqa: BLE001
        return {"code": type(e).__name__, "msg": str(e)[:300]}


def cmd_list() -> int:
    r = call("/api/v1/dev/instance/pro/list", {"page_index": 1, "page_size": 50})
    if r.get("code") != "Success":
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 1
    lst = r["data"]["list"]
    print(f"共 {r['data']['result_total']} 个实例\n")
    print(f"  {'uuid':<20}{'状态':<14}{'区域':<12}{'名称':<20}{'GPU'}")
    print("  " + "-" * 78)
    for it in lst:
        print(f"  {it['uuid']:<20}{it['status']:<14}"
              f"{it.get('region_sign', ''):<12}{it.get('name', ''):<20}"
              f"{it.get('req_gpu_amount', '')} × {it.get('gpu_spec_uuid', '')}")
    return 0


def cmd_status(uuid: str) -> int:
    r = call("/api/v1/dev/instance/pro/status", {"instance_uuid": uuid},
             method="GET")
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r.get("code") == "Success" else 1


def cmd_off(uuid: str) -> int:
    r = call("/api/v1/dev/instance/pro/power_off", {"instance_uuid": uuid})
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r.get("code") == "Success" else 1


def cmd_on(uuid: str, command: str | None, wait: bool) -> int:
    body: dict = {"instance_uuid": uuid, "payload": "gpu"}
    if command:
        body["start_command"] = command
    t0 = time.time()
    r = call("/api/v1/dev/instance/pro/power_on", body)
    print(json.dumps(r, ensure_ascii=False, indent=1))
    print(f"\n[power_on 已发出] t0 = {t0:.3f}（这是实例级 T_cold 的计时起点）")
    if r.get("code") != "Success":
        return 1
    if wait:
        for _ in range(120):
            time.sleep(10)
            s = call("/api/v1/dev/instance/pro/status",
                     {"instance_uuid": uuid}, method="GET")
            st = s.get("data")
            print(f"  +{time.time() - t0:>6.1f}s  status={st}")
            if st == "running":
                print(f"\n[实例 running] 距 power_on 发出 "
                      f"{time.time() - t0:.1f}s")
                return 0
        print("[超时] 仍未 running")
        return 1
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["list", "status", "off", "on"])
    ap.add_argument("uuid", nargs="?")
    ap.add_argument("--command", default=None)
    ap.add_argument("--no-wait", action="store_true")
    args = ap.parse_args()

    if args.cmd == "list":
        return cmd_list()
    if not args.uuid:
        raise SystemExit("需要 instance_uuid")
    if args.cmd == "status":
        return cmd_status(args.uuid)
    if args.cmd == "off":
        return cmd_off(args.uuid)
    return cmd_on(args.uuid, args.command, not args.no_wait)


if __name__ == "__main__":
    sys.exit(main())
