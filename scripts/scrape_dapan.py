"""Scrape the public Camp (王者营地) hero-rank share H5 API.

Source
------
POST https://kohcamp.qq.com/gametoolbox/hero/getsharepagedetailranklistbyid

Public share-page endpoint used by:
https://camp.qq.com/h5/webdist/hero-rank/index.html?ranktype=0

It returns the top 10 heroes for one ``(segment, position, rankId, eId)``
combination.  No login token is sent.  The authenticated
``getdetailranklistbyid`` endpoint is not called (it returns
``-30314 登录态参数不全`` without Camp login).

Segment map (H5 JS enum / tabFilter)
------------------------------------
1 = 所有段位
2 = 钻石以上（已废弃，接口无数据）
3 = 巅峰赛1350+
4 = 顶端排位
5 = 赛事（eId 过滤具体赛事）

Position map (branchFilter order)
---------------------------------
0 全部分路, 1 对抗路, 2 中路, 3 发育路, 4 游走, 5 打野

Caveat
------
The public share H5 does not expose the exact 2000-2500 巅峰赛 bracket.
1350+ and 顶端排位 are used as high-skill proxies.  If an authorized Camp
page with the 2000-2500 filter becomes available, add its mapping here rather
than guessing IDs.

Usage
-----
    # base data (faster, no event-specific calls)
    python scripts/scrape_dapan.py --no-events --segments 1 3 4 --sleep 0.4

    # event-specific KPL stats (merges into the same snapshot)
    python scripts/scrape_dapan.py --segments 5 --sleep 0.4

    # smoke test
    python scripts/scrape_dapan.py --segments 1 --positions 0 --rank-ids 0 --max-requests 1
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

import pandas as pd

API = "https://kohcamp.qq.com/gametoolbox/hero/getsharepagedetailranklistbyid"
SOURCE_PAGE = "https://camp.qq.com/h5/webdist/hero-rank/index.html?ranktype=0"

SEGMENTS = {1: "所有段位", 3: "巅峰赛1350+", 4: "顶端排位", 5: "赛事"}
POSITIONS = {0: "全部分路", 1: "对抗路", 2: "中路", 3: "发育路", 4: "游走", 5: "打野"}
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
HEADERS = {
    "Content-Type": "application/json",
    "Origin": "https://camp.qq.com",
    "Referer": SOURCE_PAGE,
    "Accept": "application/json, text/plain, */*",
    "noencrypt": "1",
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 13) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120 Mobile Safari/537.36"
    ),
}


def fetch(
    segment: int,
    position: int,
    rank_id: int,
    event_id: str | None,
    retries: int = 2,
    timeout: int = 10,
) -> dict | None:
    body = json.dumps(
        {
            "rankId": int(rank_id),
            "position": int(position),
            "segment": int(segment),
            "eId": event_id,
            "h5Get": 1,
        }
    ).encode()
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(API, data=body, headers=HEADERS, method="POST")
            with OPENER.open(req, timeout=timeout) as resp:
                payload = json.load(resp)
            if str(payload.get("returnCode")) != "0":
                return None
            return payload.get("data")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    print(
        f"[warn] fetch failed segment={segment} position={position} "
        f"rank={rank_id} eid={event_id}: {last_err}",
        flush=True,
    )
    return None


def flatten(
    data: dict,
    segment: int,
    position: int,
    rank_id: int,
    event_id: str | None,
    fetched_at: str,
) -> list[dict]:
    rows: list[dict] = []
    for item in data.get("list") or []:
        hero = item.get("heroInfo") or {}
        rows.append(
            {
                "hero_id": hero.get("heroId"),
                "hero_name": hero.get("heroName"),
                "hero_icon": hero.get("heroIcon"),
                "hero_career": hero.get("heroCareer"),
                "jump_url": hero.get("jumpUrl"),
                "win_rate": item.get("winRate"),
                "pick_rate": item.get("showRate"),
                "ban_rate": item.get("banRate"),
                "t_rank": item.get("tRank"),
                "begin_phase": item.get("beginPhase"),
                "mid_phase": item.get("midPhase"),
                "end_phase": item.get("endPhase"),
                "kill_num": item.get("killNum"),
                "output": item.get("output"),
                "money": item.get("money"),
                "money_per_min": item.get("moneyPerMin"),
                "suffer": item.get("suffer"),
                "assist": item.get("assist"),
                "tower_damage": item.get("towerDamage"),
                "tower_num": item.get("towerNum"),
                "mvp": item.get("mvp"),
                "gold_play": item.get("goldPlay"),
                "event_pick_count": item.get("pick"),
                "event_ban_count": item.get("ban"),
                "segment": segment,
                "segment_name": SEGMENTS.get(segment, str(segment)),
                "position": position,
                "position_name": POSITIONS.get(position, str(position)),
                "rank_id": rank_id,
                "event_id": event_id,
                "event_name": None,
                "api_update_time": data.get("updateTime"),
                "source": "camp.qq.com/h5/webdist/hero-rank",
                "source_url": SOURCE_PAGE,
                "fetched_at": fetched_at,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/external/dapan"))
    parser.add_argument("--sleep", type=float, default=0.5, help="seconds between requests")
    parser.add_argument("--no-events", action="store_true", help="skip segment 5 event-specific calls")
    parser.add_argument("--segments", type=int, nargs="+", default=sorted(SEGMENTS))
    parser.add_argument("--positions", type=int, nargs="+", default=sorted(POSITIONS))
    parser.add_argument("--rank-ids", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-requests", type=int, default=0, help="0 = no limit")
    parser.add_argument("--fail-fast", action="store_true", help="stop after 5 consecutive failures")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now().isoformat(timespec="seconds")
    rows: list[dict] = []
    requests = 0
    failed = 0
    consecutive = 0
    stopped = False
    event_names: dict[str, str] = {}
    stamp = datetime.now().strftime("%Y%m%d")
    csv_path = args.out_dir / f"camp_hero_rank_{stamp}.csv"

    def save() -> None:
        if not rows:
            print("[dapan] no rows to save", flush=True)
            return
        df = pd.DataFrame(rows)
        df = df.drop_duplicates(
            subset=["segment", "position", "event_id", "rank_id", "hero_id"], keep="first"
        )
        if csv_path.exists():
            try:
                old = pd.read_csv(csv_path)
                df = pd.concat([old, df], ignore_index=True)
                df = df.drop_duplicates(
                    subset=["segment", "position", "event_id", "rank_id", "hero_id"], keep="first"
                )
            except Exception as exc:
                print(f"[warn] merge existing snapshot failed: {exc}", flush=True)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        try:
            df.to_parquet(csv_path.with_suffix(".parquet"), index=False)
        except Exception as exc:
            print(f"[warn] parquet write skipped: {exc}", flush=True)

        meta = {
            "source": "王者营地 H5 英雄热度榜（公开分享页）",
            "api": API,
            "source_page": SOURCE_PAGE,
            "fetched_at": fetched_at,
            "api_update_times": sorted({str(x) for x in df["api_update_time"].dropna().unique()}),
            "requests": requests,
            "failed_requests": failed,
            "stopped": stopped,
            "rows": int(len(df)),
            "unique_heroes": int(df["hero_id"].nunique()),
            "segments": {str(k): v for k, v in SEGMENTS.items() if k in args.segments},
            "positions": {str(k): v for k, v in POSITIONS.items() if k in args.positions},
            "rank_ids": args.rank_ids,
            "event_names": event_names,
            "caveats": [
                "公开分享页每次仅返回 Top 10，不是全量英雄榜。",
                "公开 H5 没有精确的 2000-2500 巅峰赛分段；使用 巅峰赛1350+ / 顶端排位 作为高手代理。",
                "未调用需要登录态的 getdetailranklistbyid 接口。",
                "showRate=登场率，banRate=Ban率，winRate=胜率；赛事 segment=5 时 pick/ban 为场次计数。",
            ],
        }
        (args.out_dir / f"camp_hero_rank_{stamp}.meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
        print(f"[dapan] wrote {csv_path}", flush=True)

    try:
        for segment in args.segments:
            for position in args.positions:
                for rank_id in args.rank_ids:
                    if args.max_requests and requests >= args.max_requests:
                        stopped = True
                        break
                    print(
                        f"[req] segment={segment} position={position} rank={rank_id}",
                        flush=True,
                    )
                    data = fetch(segment, position, rank_id, None)
                    requests += 1
                    if not data:
                        failed += 1
                        consecutive += 1
                        if args.fail_fast and consecutive >= 5:
                            print("[dapan] too many consecutive failures; stopping", flush=True)
                            stopped = True
                            break
                    else:
                        consecutive = 0
                        rows.extend(flatten(data, segment, position, rank_id, None, fetched_at))
                        for ev in (data.get("filter") or {}).get("eventList") or []:
                            if ev.get("eId"):
                                event_names[str(ev["eId"])] = str(ev.get("name"))
                    time.sleep(args.sleep)
                if stopped:
                    break

                if segment == 5 and not args.no_events and event_names:
                    for eid, ename in event_names.items():
                        for rank_id in (0, 1):
                            if args.max_requests and requests >= args.max_requests:
                                stopped = True
                                break
                            print(
                                f"[req] segment=5 event={eid} position={position} rank={rank_id}",
                                flush=True,
                            )
                            data = fetch(segment, position, rank_id, eid)
                            requests += 1
                            if not data:
                                failed += 1
                                consecutive += 1
                            else:
                                consecutive = 0
                                batch = flatten(
                                    data, segment, position, rank_id, eid, fetched_at
                                )
                                for r in batch:
                                    r["event_name"] = ename
                                rows.extend(batch)
                            time.sleep(args.sleep)
                        if stopped:
                            break
                if stopped:
                    break
            if stopped:
                break
    except KeyboardInterrupt:
        print("[dapan] interrupted; saving partial data", flush=True)
        stopped = True
    finally:
        save()


if __name__ == "__main__":
    main()
