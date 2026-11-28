"""Crawl public 91m (苏苏的荣耀助手) data.

Only public endpoints are used.  Login-protected ``method=game`` endpoints
(team dashboard / personal BP / prediction) are deliberately skipped.

Public data:
  * getRanking (aid=0 hero stats, 2 players, 3 equipment, 16 trend, 18 skins,
    19 fight power, 22 summoner skills, 23 positions)
  * getHeroUpdate (official version-update calendar)
  * getHeroChartsLog (per-hero daily win/pick/ban/heat, 2019-09 -> today,
    for 巅峰千强/赛事/顶端排位/1350+/全分段)
  * getHeroInfo (per-hero current stats, relations, performance)
  * getSearch (search index)

Outputs under ``data/processed/91m`` and ``reports/91m_public_crawl.json``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.91m.top/hero/app"
OUT = ROOT / "data/processed/91m"
RAW = OUT / "raw"
REPORT = ROOT / "reports/91m_public_crawl.json"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36",
    "Referer": "https://pvp.91m.top/",
}
RANKING_AIDS = {
    0: "hero_stats",
    2: "players",
    3: "equipment",
    7: "rank_scores",
    16: "hero_trend",
    18: "skins",
    19: "hero_fight_power",
    22: "summoner_skills",
    23: "positions",
}


def get(session: requests.Session, **params) -> dict:
    params.setdefault("gameType", "wzry")
    last = None
    for attempt in range(3):
        try:
            r = session.get(API, params=params, headers=HEADERS, timeout=45)
            r.raise_for_status()
            payload = r.json()
            if payload.get("status", {}).get("code") != 200:
                raise RuntimeError(f"api code={payload.get('status', {}).get('code')} msg={payload.get('status', {}).get('msg')}")
            return payload
        except Exception as exc:
            last = exc
            time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"request failed {params}: {last}")


def save_gz(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8")))


def load_gz(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def parse_chart(hero_id: int, hero_name: str, payload: dict) -> tuple[list[dict], list[str]]:
    data = payload["data"]
    result = data.get("result") or {}
    columns = result.get("columns") or []
    rows = result.get("rows") or []
    long_rows: list[dict] = []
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
            long_rows.append(
                {
                    "date": date,
                    "hero_id": hero_id,
                    "hero_name": hero_name,
                    "bracket": bracket,
                    "win_rate": win,
                    "pick_rate": pick,
                    "ban_rate": ban,
                    "heat": heat,
                }
            )
    update_dates = []
    series = (data.get("extend") or {}).get("series") or {}
    for item in (series.get("markLine") or {}).get("data") or []:
        if item.get("name") == "有更新" and item.get("xAxis"):
            update_dates.append(str(item["xAxis"])[:10])
    return long_rows, sorted(set(update_dates))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sleep", type=float, default=0.25)
    ap.add_argument("--skip-charts", action="store_true")
    ap.add_argument("--skip-info", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)
    heroes = pd.read_parquet(args.heroes)
    heroes = heroes[["hero_id", "hero_name"]].drop_duplicates("hero_id").sort_values("hero_id")
    targets = heroes.to_dict("records")
    if args.limit:
        targets = targets[: args.limit]

    session = requests.Session()
    started = datetime.now().isoformat(timespec="seconds")
    report = {
        "source": "https://pvp.91m.top / https://api.91m.top/hero/app",
        "started_at": started,
        "public_endpoints": {},
        "skipped_login_endpoints": [
            "method=game&type=getGameHome",
            "method=game&type=getGameBP",
            "method=game&type=getGameBPFile",
            "method=game&type=getGameDashboard",
            "method=game&type=getGamePrediction",
            "method=game&type=getTeamInfo",
            "type=getChallenge",
        ],
        "heroes": len(targets),
        "charts_ok": 0,
        "charts_failed": [],
        "info_ok": 0,
        "info_failed": [],
    }

    # One-shot metadata endpoints.
    for name, params in {
        "app_info": {"type": "getAppInfo"},
        "app_home": {"type": "getAppHome"},
        "hero_update": {"type": "getHeroUpdate"},
        "search": {"type": "getSearch"},
    }.items():
        try:
            payload = get(session, **params)
            save_gz(RAW / f"{name}.json.gz", payload)
            report["public_endpoints"][name] = {"ok": True, "bytes": len(json.dumps(payload))}
        except Exception as exc:
            report["public_endpoints"][name] = {"ok": False, "error": str(exc)}
        time.sleep(args.sleep)

    # Current ranking snapshots.
    for aid, label in RANKING_AIDS.items():
        try:
            payload = get(
                session,
                type="getRanking",
                aid=aid,
                bid=0,
                cid=0,
                did=0,
                eid="b",
            )
            save_gz(RAW / f"ranking_{aid}_{label}.json.gz", payload)
            result = (payload.get("data") or {}).get("result") or {}
            rows = result.get("rows") if isinstance(result, dict) else None
            report["public_endpoints"][f"ranking_{aid}_{label}"] = {
                "ok": True,
                "rows": len(rows) if isinstance(rows, list) else None,
            }
        except Exception as exc:
            report["public_endpoints"][f"ranking_{aid}_{label}"] = {"ok": False, "error": str(exc)}
        time.sleep(args.sleep)

    daily_rows: list[dict] = []
    update_rows: list[dict] = []
    info_rows: list[dict] = []
    for idx, target in enumerate(targets, 1):
        hid = int(target["hero_id"])
        name = str(target["hero_name"])
        chart_path = RAW / f"hero_{hid}_charts.json.gz"
        info_path = RAW / f"hero_{hid}_info.json.gz"

        if not args.skip_charts:
            try:
                payload = load_gz(chart_path) if chart_path.exists() else get(session, type="getHeroChartsLog", id=hid)
                if not chart_path.exists():
                    save_gz(chart_path, payload)
                rows, updates = parse_chart(hid, name, payload)
                daily_rows.extend(rows)
                update_rows.extend({"hero_id": hid, "hero_name": name, "date": d} for d in updates)
                report["charts_ok"] += 1
            except Exception as exc:
                report["charts_failed"].append({"hero_id": hid, "hero": name, "error": str(exc)})
            time.sleep(args.sleep)

        if not args.skip_info:
            try:
                payload = load_gz(info_path) if info_path.exists() else get(session, type="getHeroInfo", id=hid)
                if not info_path.exists():
                    save_gz(info_path, payload)
                hi = (payload.get("data") or {}).get("heroInfo") or {}
                info_rows.append(
                    {
                        "hero_id": hid,
                        "hero_name": name,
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
                report["info_ok"] += 1
            except Exception as exc:
                report["info_failed"].append({"hero_id": hid, "hero": name, "error": str(exc)})
            time.sleep(args.sleep)

        if idx % 10 == 0:
            print(f"[91m] {idx}/{len(targets)} charts={report['charts_ok']} info={report['info_ok']}", flush=True)

    if daily_rows:
        daily = pd.DataFrame(daily_rows)
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
        daily.to_parquet(args.out / "hero_daily.parquet", index=False)
        report["daily_rows"] = len(daily)
        report["daily_heroes"] = int(daily["hero_id"].nunique())
        report["daily_date_min"] = str(daily["date"].min().date())
        report["daily_date_max"] = str(daily["date"].max().date())
        report["daily_brackets"] = daily["bracket"].value_counts().to_dict()
    if update_rows:
        pd.DataFrame(update_rows).to_parquet(args.out / "hero_update_dates.parquet", index=False)
        report["update_rows"] = len(update_rows)
    if info_rows:
        pd.DataFrame(info_rows).to_parquet(args.out / "hero_info.parquet", index=False)
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("heroes", "charts_ok", "charts_failed", "info_ok", "info_failed")}, ensure_ascii=False, indent=1))
    print(f"[91m] wrote {args.out} and {REPORT}")


if __name__ == "__main__":
    main()
