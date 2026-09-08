#!/usr/bin/env python3
"""真实电网碳强度下载器 — 把论文 §6.4 的合成 trace 换成真实数据。

三个真实来源（按可达性/免 key 排序）：
  1. UK  —— National Grid ESO「Carbon Intensity API」（carbonintensity.org.uk，免费、无需 key）
           endpoint: GET /intensity/date/YYYY-MM-DD → 48 条半小时粒度，intensity.actual (gCO2/kWh)
  2. CAISO —— California ISO «OASIS API»（公开，但本机实测超时，可能需网络可达或加 header）
           http://oasis.caiso.com/oasisapi/... （见 CAISO_ENDPOINT 注释）
  3. RTE  —— France «Eco2mix»（本机 404/超时，改用 services.rte-france.com 或 opendatasoft 需自配）
           https://od-api.opendatasoft.com/api/explore/v2.1/catalog/datasets/<id>/records

用法：
  # UK 一整月（2024-01 每天 48 点）→ data/carbon/uk_2024-01.csv
  python scripts/fetch_carbon.py --source uk --start 2024-01-01 --end 2024-01-31 \
      --out data/carbon/uk_2024-01.csv

  # 拉一年（默认）
  python scripts/fetch_carbon.py --source uk --year 2024

产出（CASB 约定 schema）：
  <out>: csv, 序列 "elapsed_ms,carbon_intensity_gco2_kwh,profile"（elapsed_ms 从 0 步进 30min=1800000ms）
  <out>.meta.json: 来源/网络/起止/说明

诚实边界：
  - UK API 为半小时粒度（30min），非论文的 5min；如需 5min 需用 Elexon BMRS（需下载方自行开通 API key）。
  - 本机对 CAISO/RTE 不可达，脚本提供端点但需在可达网络运行，或用 --source uk 直接产出。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

# 半小时 = 1,800,000 ms（UK API 粒度）
UK_STEP_MS = 30 * 60 * 1000
UK_BASE = "https://api.carbonintensity.org.uk/intensity/date/{day}"

# CAISO：公开，但本机不可达；保留正确 queryname，需网络可达 + 视情况加 token
CAISO_URL = (
    "https://oasis.caiso.com/oasisapi/SingleZip"
    "?queryname=SLD_FCST&version=1"
    "&startdatetime={start}&enddatetime={end}"
)

# RTE：Eco2mix；端点/数据集可能变，需自配 dataset id
RTE_URL = (
    "https://od-api.opendatasoft.com/api/explore/v2.1/catalog/datasets"
    "/{dataset}/records?limit={limit}&select=date,co2"
)


def _http_get_json(url: str, timeout: int = 30):
    """顺手做一次轻量 GET，返回 JSON。仅标准库 + urllib。"""
    import urllib.request

    req = urllib.request.Request(url, headers={"User-Agent": "gearbox/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_uk(day: str) -> list[dict]:
    """拉 UK 某天 48 个半小时点，返回 [{elapsed_ms, carbon_intensity, from_iso}]。"""
    url = UK_BASE.format(day=day)
    data = _http_get_json(url).get("data", [])
    points = []
    # 该日零点作为起点
    t0 = datetime(int(day[:4]), int(day[5:7]), int(day[8:10]), tzinfo=timezone.utc)
    for i, row in enumerate(data):
        val = (row.get("intensity") or {}).get("actual")
        if val is None:
            val = (row.get("intensity") or {}).get("forecast")
        points.append({
            "elapsed_ms": i * UK_STEP_MS,
            "carbon_intensity_gco2_kwh": float(val) if val is not None else None,
            "from_iso": row.get("from", ""),
        })
    return points


def fetch_caiso(start: str, end: str) -> list[dict]:
    """CAISO OASIS（本机不可达，预留）。返回同 schema。"""
    url = CAISO_URL.format(start=start, end=end)
    # OASIS 默认返回 zip；此处仅探测可达性，真实解析需解 zip 后按 queryname 解析。
    raise NotImplementedError(
        f"CAISO OASIS 需要解 zip + 解析 XML，且本机不可达。端点已保留：\n{url}\n"
        "请在可达网络按 OASIS 文档实现，或改用 --source uk。"
    )


def fetch_rte(dataset: str, limit: int) -> list[dict]:
    """RTE Eco2mix（本机不可达，预留）。返回同 schema。"""
    url = RTE_URL.format(dataset=dataset, limit=limit)
    raise NotImplementedError(
        f"RTE Eco2mix 端点/数据集可能变更，本机不可达。端点已保留：\n{url}\n"
        "请按 RTE Open Data 文档更新 dataset id，或改用 --source uk。"
    )


def days_between(start: str, end: str):
    d = datetime(int(start[:4]), int(start[5:7]), int(start[8:10]))
    e = datetime(int(end[:4]), int(end[5:7]), int(end[8:10]))
    while d <= e:
        yield d.strftime("%Y-%m-%d")
        d += timedelta(days=1)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    p = argparse.ArgumentParser(description="下载真实电网碳强度（UK/CAISO/RTE）")
    p.add_argument("--source", default="uk", choices=["uk", "caiso", "rte"])
    p.add_argument("--start", help="起始日期 YYYY-MM-DD")
    p.add_argument("--end", help="结束日期 YYYY-MM-DD（含）")
    p.add_argument("--year", type=int, help="快捷：拉一整年")
    p.add_argument("--out", help="输出 CSV 路径")
    p.add_argument("--sleep", type=float, default=0.3, help="每次请求间隔 (s)，避免限流")
    p.add_argument("--dataset", default="eco2mix-national-tr", help="RTE dataset id")
    args = p.parse_args()

    if args.year:
        args.start = f"{args.year}-01-01"
        args.end = f"{args.year}-12-31"
    if not (args.start and args.end):
        print("需 --start/--end 或 --year")
        return 1

    out = args.out or f"data/carbon/{args.source}_{args.start}_{args.end}.csv"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    rows: list[dict] = []
    src_meta = {"source": args.source, "start": args.start, "end": args.end}

    if args.source == "uk":
        for day in days_between(args.start, args.end):
            try:
                pts = fetch_uk(day)
                rows.extend(pts)
                print(f"  {day}: {len(pts)} 点", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f"  {day}: 失败 {exc}", file=sys.stderr)
            time.sleep(args.sleep)
    elif args.source == "caiso":
        rows = fetch_caiso(args.start, args.end)  # 可能 raise NotImplementedError
    elif args.source == "rte":
        rows = fetch_rte(args.dataset, 1000)

    # 写出（对齐 CASB carbon_trace schema）
    valid = [r for r in rows if r.get("carbon_intensity_gco2_kwh") is not None]
    if not valid:
        print("⚠️ 未取到任何有效数据点。若 CAISO/RTE 请检查网络可达性；UK 应能拉到。")
        return 1

    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["elapsed_ms", "carbon_intensity_gco2_kwh", "profile"])
        for r in valid:
            w.writerow([int(r["elapsed_ms"]), round(float(r["carbon_intensity_gco2_kwh"]), 3),
                        args.source])

    # 元数据
    meta_path = out + ".meta.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump({**src_meta,
                   "interval_ms": UK_STEP_MS,
                   "n_points": len(valid),
                   "note": "真实电网碳强度；UK 为 30min 粒度 (carbonintensity.org.uk)",
                   "warning": "CAISO/RTE 本机不可达，仅保留端点"}, fh, indent=2)

    print("=" * 60)
    print(f"来源: {args.source} | 点数: {len(valid)} | 粒度: 30min")
    print(f"CSV 已写: {out}")
    print(f"meta 已写: {meta_path}")
    print("（可接着用 eval/metrics.py 或 pareto.py 消费这份真实 carbon_trace）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
