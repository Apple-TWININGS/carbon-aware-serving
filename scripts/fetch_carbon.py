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
  - 本机对 CAISO/RTE 的实时 API 不可达。CAISO 改用 **EPA eGRID 年度/子区真实平均碳强度**（CAMX）：
    非时序、单一年均值，无法驱动逐帧切换，但作为 CAISO 区真实基准（比论文幻觉 mean=251 更接近实际）。
  - 用法新增 --source egrid（读已下载的 eGRID xlsx），提供 CAISO 真实碳强度常数。
  - **RTE/France** 实时碳强度需凭据：RTE 官网 API（services.rte-france.com，需申请 token）
    或 electricitymaps（api.electricitymap.org，需 API key）。两者本机均无凭据、不可达；
    脚本保留端点和字段，有凭据者按文档填入即可。**本库绝不伪造 France 数据。**
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime, timedelta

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
        "请在可达网络按 OASIS 文档实现，或改用 --source uk / --source egrid。"
    )


def fetch_egrid(xlsx_path: str, subregion: str = "CAMX",
                step_ms: int = UK_STEP_MS, n_points: int = 48) -> list[dict]:
    """从 EPA eGRID 年度 xlsx 读某子区的真实 CO2 输出率，产出常数碳强度序列。

    备注：CAISO 子区为 'CAMX'（WECC California）。eGRID 是**年度/子区平均**碳强度，
    非时序；此处返回长度为 n_points 的常数序列，作为 CAISO 区真实基准。
    计算：lb/MWh * 453.592 / 1000 = gCO2/kWh。
    """
    import pandas as pd

    df = pd.read_excel(xlsx_path, sheet_name="SRL22")
    row = df[df["eGRID subregion acronym"].astype(str).str.upper() == subregion.upper()]
    if row.empty:
        raise ValueError(f"eGRID 未找到子区 {subregion}（可用: {df['eGRID subregion acronym'].unique().tolist()}）")
    rate_lb_mwh = float(row.iloc[0]["eGRID subregion annual CO2 total output emission rate (lb/MWh)"])
    g_per_kwh = rate_lb_mwh * 453.592 / 1000.0
    return [{"elapsed_ms": i * step_ms, "carbon_intensity_gco2_kwh": round(g_per_kwh, 3),
             "from_iso": f"egrid_{subregion}"} for i in range(n_points)]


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

    p = argparse.ArgumentParser(description="下载真实电网碳强度（UK/CAISO/RTE/eGRID）")
    p.add_argument("--source", default="uk", choices=["uk", "caiso", "rte", "egrid"])
    p.add_argument("--start", help="起始日期 YYYY-MM-DD")
    p.add_argument("--end", help="结束日期 YYYY-MM-DD（含）")
    p.add_argument("--year", type=int, help="快捷：拉一整年")
    p.add_argument("--out", help="输出 CSV 路径")
    p.add_argument("--sleep", type=float, default=0.3, help="每次请求间隔 (s)，避免限流")
    p.add_argument("--dataset", default="eco2mix-national-tr", help="RTE dataset id")
    p.add_argument("--egrid-xlsx", default="data/carbon/raw/egrid2022_data.xlsx",
                   help="EPA eGRID 年度 xlsx（--source egrid 用）")
    p.add_argument("--subregion", default="CAMX", help="eGRID 子区（CAISO=CAMX）")
    args = p.parse_args()

    if args.source == "egrid":
        # eGRID 为年度均值常数，无需日期；直接产出常数序列
        rows = fetch_egrid(args.egrid_xlsx, args.subregion)
        out = args.out or f"data/carbon/{args.source}_{args.subregion}.csv"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        valid = rows
    else:
        if args.year:
            args.start = f"{args.year}-01-01"
            args.end = f"{args.year}-12-31"
        if not (args.start and args.end):
            print("需 --start/--end 或 --year")
            return 1
        out = args.out or f"data/carbon/{args.source}_{args.start}_{args.end}.csv"
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        if args.source == "uk":
            rows = []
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

    # 元数据（egrid 用子区+年度，无日期；其它用日期区间）
    meta_path = out + ".meta.json"
    if args.source == "egrid":
        src_meta = {"source": args.source, "subregion": args.subregion,
                    "granularity": "annual-regional (EPA eGRID)"}
        note = "EPA eGRID 年度/子区平均碳强度（CAMX=CAISO）；非时序常数，仅作真实基准"
        warning = "非5min时序；实时调度需 OASIS 5min（本机不可达）"
    else:
        src_meta = {"source": args.source, "start": args.start, "end": args.end}
        note = "真实电网碳强度；UK 为 30min 粒度 (carbonintensity.org.uk)"
        warning = "CAISO/RTE 实时端点本机不可达"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump({**src_meta, "interval_ms": UK_STEP_MS, "n_points": len(valid),
                   "note": note, "warning": warning}, fh, indent=2)

    print("=" * 60)
    print(f"来源: {args.source} | 点数: {len(valid)}")
    if args.source == "egrid":
        print(f"子区: {args.subregion} | 碳强度: {valid[0]['carbon_intensity_gco2_kwh']} gCO2/kWh (年度均值)")
    else:
        print("粒度: 30min")
    print(f"CSV 已写: {out}")
    print(f"meta 已写: {meta_path}")
    print("（可接着用 eval/metrics.py 或 pareto.py 消费这份真实 carbon_trace）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
