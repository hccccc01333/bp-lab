"""Fetch the Camp peak-tournament leaderboard with an authorized login.

The endpoint is the H5 peak list used by the Camp app:

    POST https://kohcamp.qq.com/game/getpeakranklist

Unlike the public hero-rank share page, this needs the Camp login headers.
It returns rankList entries with roleId/userId/openid/rankScore, which lets us
pick 2000-2500 peak players and then query their public battle records.

Usage:
    python scripts/scrape_camp_peak.py --area-type 3 --branch-type 7 \
        --min-score 2000 --max-score 2500 \
        --out data/external/camp_peak
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camp_crypto import parse_json_response  # noqa: E402

URL = "https://kohcamp.qq.com/game/getpeakranklist"
BRANCH = {1: "对抗路", 2: "中路", 3: "发育路", 4: "打野", 5: "游走", 6: "全能", 7: "总榜"}
AREA = {1: "QQ安卓", 2: "QQ苹果", 3: "微信安卓", 4: "微信苹果"}


def auth_headers(auth: dict) -> dict:
    return {
        "Content-Type": "application/json",
        "User-Agent": "okhttp/4.9.1",
        "Origin": "https://camp.qq.com",
        "Referer": "https://camp.qq.com/",
        "gameOpenId": auth.get("gameOpenId", ""),
        "openId": auth.get("openId", ""),
        "token": auth.get("token", ""),
        "gameRoleId": auth.get("roleId", ""),
        "userId": auth.get("userId", ""),
        "cChannelId": "10003391",
        "cCurrentGameId": "20001",
        "cGameId": "20001",
        "gameId": "20001",
        "cSystem": "android",
        "cClientVersionName": "10.111.0323",
    }


def fetch(auth: dict, area_type: int, branch_type: int, rank_date_type: int, page_size: int) -> dict:
    body = {
        "cSystem": "android",
        "h5Get": 1,
        "roleId": int(auth["roleId"]),
        "areaType": int(area_type),
        "page": 1,
        "pageSize": int(page_size),
        "branchType": int(branch_type),
        "rankDateType": int(rank_date_type),
    }
    req = urllib.request.Request(
        URL,
        data=json.dumps(body).encode("utf-8"),
        headers=auth_headers(auth),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"peak rank HTTP {exc.code}: {exc.read()[:300]!r}")
    payload = parse_json_response(raw, auth.get("userKey"))
    if "rankList" not in payload:
        raise SystemExit(f"peak rank response missing rankList: {str(payload)[:500]}")
    return payload


def mask(value: str, keep: int = 3) -> str:
    value = str(value or "")
    return value[:keep] + "***" + value[-keep:] if len(value) > keep * 2 else "***"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auth", type=Path, default=Path(".secrets/camp_auth.json"))
    parser.add_argument("--area-type", type=int, default=3, help="legacy single value")
    parser.add_argument("--branch-type", type=int, default=7, help="legacy single value")
    parser.add_argument("--rank-date-type", type=int, default=0, help="legacy single value")
    parser.add_argument("--area-types", type=int, nargs="+", default=None)
    parser.add_argument("--branch-types", type=int, nargs="+", default=None)
    parser.add_argument("--rank-date-types", type=int, nargs="+", default=None)
    parser.add_argument("--page-size", type=int, default=500)
    parser.add_argument("--min-score", type=float, default=2000)
    parser.add_argument("--max-score", type=float, default=2500)
    parser.add_argument("--sleep", type=float, default=0.6)
    parser.add_argument("--out", type=Path, default=Path("data/external/camp_peak"))
    args = parser.parse_args()

    area_types = args.area_types or [args.area_type]
    branch_types = args.branch_types or [args.branch_type]
    date_types = args.rank_date_types or [args.rank_date_type]
    auth = json.loads(args.auth.read_text(encoding="utf-8"))
    args.out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    total = 0

    import csv

    for area in area_types:
        for branch in branch_types:
            for date_type in date_types:
                payload = fetch(auth, area, branch, date_type, args.page_size)
                rows = payload.get("rankList") or []
                score_field = "lastDayScore" if date_type == 1 else "rankScore"
                rank_field = "lastDayRank" if date_type == 1 else "rankNo"
                filtered = []
                for r in rows:
                    raw_score = r.get(score_field, r.get("rankScore"))
                    try:
                        score = float(raw_score or 0)
                    except (TypeError, ValueError):
                        score = 0.0
                    if args.min_score <= score <= args.max_score:
                        filtered.append(
                            {
                                "rankNo": r.get(rank_field, r.get("rankNo")),
                                "rankScore": score,
                                "rawRankScore": r.get("rankScore"),
                                "lastDayScore": r.get("lastDayScore"),
                                "lastDayRank": r.get("lastDayRank"),
                                "rankDateType": date_type,
                                "areaType": area,
                                "branchType": branch,
                                "roleId": r.get("roleId"),
                                "userId": r.get("userId"),
                                "openid": r.get("openid"),
                                "nickname": r.get("nickname"),
                                "gamePlayerName": r.get("gamePlayerName"),
                                "gradeLevel": r.get("gradeLevel"),
                                "areaId": r.get("areaId"),
                                "areaName": r.get("areaName"),
                                "serverName": r.get("serverName"),
                            }
                        )
                base = f"peak_{area}_{branch}_{date_type}_{stamp}"
                raw_path = args.out / f"{base}.json"
                raw_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                csv_path = args.out / f"{base}.csv"
                if filtered:
                    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
                        writer = csv.DictWriter(fh, fieldnames=list(filtered[0].keys()))
                        writer.writeheader()
                        writer.writerows(filtered)
                    total += len(filtered)
                print(
                    f"[peak] area={area}({AREA.get(area)}) branch={branch}({BRANCH.get(branch)}) "
                    f"dateType={date_type} rows={len(rows)} in[{args.min_score},{args.max_score}]={len(filtered)}",
                    flush=True,
                )
                time.sleep(max(0.0, args.sleep))
    print(f"[peak] snapshots={len(area_types)*len(branch_types)*len(date_types)} players={total}")


if __name__ == "__main__":
    main()
