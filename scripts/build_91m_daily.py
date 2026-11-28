"""Build compact 91m tables from cached raw JSON (no new requests).

The crawler saved all 133 hero chart files, but a single 1.1M-row DataFrame
exceeded memory while writing parquet.  This script streams one hero at a time
into a ParquetWriter instead.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/processed/91m"
RAW = OUT / "raw"
REPORT = ROOT / "reports/91m_public_crawl.json"

SCHEMA = pa.schema(
    [
        ("date", pa.date32()),
        ("hero_id", pa.int32()),
        ("hero_name", pa.string()),
        ("bracket", pa.string()),
        ("win_rate", pa.float32()),
        ("pick_rate", pa.float32()),
        ("ban_rate", pa.float32()),
        ("heat", pa.float32()),
    ]
)


def load(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def chart_rows(hero_id: int, hero_name: str, payload: dict):
    data = payload["data"]
    rows = (data.get("result") or {}).get("rows") or []
    updates = []
    series = (data.get("extend") or {}).get("series") or {}
    for item in (series.get("markLine") or {}).get("data") or []:
        if item.get("name") == "有更新" and item.get("xAxis"):
            updates.append(str(item["xAxis"])[:10])
    for row in rows:
        date = str(row.get("日期", ""))[:10]
        if not date:
            continue
        heat = row.get("热度")
        for bracket in ("巅峰千强", "赛事", "顶端排位", "1350+", "全分段"):
            win = row.get(f"{bracket}:胜率")
            pick = row.get(f"{bracket}:出场")
            ban = row.get(f"{bracket}:禁用")
            if win is None and pick is None and ban is None:
                continue
            yield {
                "date": date,
                "hero_id": hero_id,
                "hero_name": hero_name,
                "bracket": bracket,
                "win_rate": win,
                "pick_rate": pick,
                "ban_rate": ban,
                "heat": heat,
            }
    return updates


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW.glob("hero_*_charts.json.gz"))
    info_files = {int(p.name.split("_")[1]): p for p in RAW.glob("hero_*_info.json.gz")}
    writer = pq.ParquetWriter(OUT / "hero_daily.parquet", SCHEMA, compression="zstd")
    update_rows = []
    info_rows = []
    total = 0
    heroes = 0
    for path in files:
        hid = int(path.name.split("_")[1])
        payload = load(path)
        hero_name = None
        # chart payload doesn't carry the name; use info or hero table later
        info_path = info_files.get(hid)
        if info_path and info_path.exists():
            hi = (load(info_path).get("data") or {}).get("heroInfo") or {}
            hero_name = hi.get("name")
            info_rows.append(
                {
                    "hero_id": hid,
                    "hero_name": hero_name,
                    "ban_rate": json.dumps(hi.get("banRate"), ensure_ascii=False),
                    "pick_rate": json.dumps(hi.get("pickRate"), ensure_ascii=False),
                    "win_rate": json.dumps(hi.get("winRate"), ensure_ascii=False),
                    "bp_rate": json.dumps(hi.get("bpRate"), ensure_ascii=False),
                    "score": json.dumps(hi.get("score"), ensure_ascii=False),
                    "dominance_rate": hi.get("dominanceRate"),
                    "relation": json.dumps(hi.get("relation"), ensure_ascii=False),
                    "feature": json.dumps(hi.get("feature"), ensure_ascii=False),
                    "trend": json.dumps(hi.get("trend"), ensure_ascii=False),
                    "label": hi.get("label"),
                    "updated_at": hi.get("updated_at"),
                }
            )
        if not hero_name:
            hero_name = str(hid)
        batch = list(chart_rows(hid, hero_name, payload))
        total += len(batch)
        heroes += 1
        if batch:
            df = pd.DataFrame(batch)
            df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
            for col in ("win_rate", "pick_rate", "ban_rate", "heat"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            table = pa.Table.from_pandas(df, schema=SCHEMA, preserve_index=False)
            writer.write_table(table)
        # update markers
        series = (payload.get("data") or {}).get("extend", {}).get("series", {})
        for item in (series.get("markLine") or {}).get("data") or []:
            if item.get("name") == "有更新" and item.get("xAxis"):
                update_rows.append(
                    {"hero_id": hid, "hero_name": hero_name, "date": str(item["xAxis"])[:10]}
                )
        if heroes % 20 == 0:
            print(f"[91m-build] {heroes}/{len(files)} rows={total}", flush=True)
    writer.close()

    if update_rows:
        pd.DataFrame(update_rows).to_parquet(OUT / "hero_update_dates.parquet", index=False)
    if info_rows:
        pd.DataFrame(info_rows).to_parquet(OUT / "hero_info.parquet", index=False)

    # current hero stats from ranking_0
    current_path = RAW / "ranking_0_hero_stats.json.gz"
    if current_path.exists():
        payload = load(current_path)
        rows = ((payload.get("data") or {}).get("result") or {}).get("rows") or []
        cur = pd.DataFrame(rows)
        for col in cur.columns:
            cur[col] = cur[col].map(
                lambda x: json.dumps(x, ensure_ascii=False)
                if isinstance(x, (list, dict))
                else (None if x == "--" else x)
            )
        cur = cur.astype(str)
        cur.to_parquet(OUT / "hero_current.parquet", index=False)

    summary = {
        "hero_daily_rows": int(total),
        "hero_chart_files": len(files),
        "hero_update_rows": len(update_rows),
        "hero_info_rows": len(info_rows),
        "daily_heroes": heroes,
    }
    if (OUT / "hero_daily.parquet").exists():
        daily = pq.read_table(OUT / "hero_daily.parquet", columns=["date", "bracket", "hero_id"])
        summary["date_min"] = str(daily.column("date").to_pandas().min())
        summary["date_max"] = str(daily.column("date").to_pandas().max())
        summary["brackets"] = daily.column("bracket").to_pandas().value_counts().to_dict()
        summary["unique_heroes"] = int(daily.column("hero_id").to_pandas().nunique())
    (ROOT / "reports/91m_build.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
