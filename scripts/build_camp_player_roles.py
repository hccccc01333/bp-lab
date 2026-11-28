"""Build a privacy-preserving player-game table from Camp battle details.

Each Camp battle detail contains:
  * redTeam/blueTeam pickHeros + banHeros + gameResult
  * redRoles/blueRoles: all 10 players, roleId/userId, heroBehavior
    (career win/loss/score for the hero), and battleStats (post-game stats)

This script emits one row per player-game with hashed player ids, so it can be
used for player-hero mastery / one-trick analysis without exposing raw ids.
It is for analysis and post-game quality weighting; career stats are a current
snapshot, not a point-in-time pre-draft feature.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


def _hash(value) -> str:
    return hashlib.sha256(str(value or "").encode("utf-8")).hexdigest()[:12]


def _pct(value) -> float:
    try:
        return float(str(value).replace("%", "")) / 100.0
    except (TypeError, ValueError):
        return float("nan")


def _num(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def parse_detail(path: Path) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    data = payload.get("data") or {}
    battle = data.get("battle") or {}
    all_heroes = []
    for team_key in ("redTeam", "blueTeam"):
        team = data.get(team_key) or {}
        all_heroes.extend(int(x.get("heroId") or 0) for x in (team.get("pickHeros") or []))
        all_heroes.extend(int(x.get("heroId") or 0) for x in (team.get("banHeros") or []))
    raw_key = f"{battle.get('dtEventTime','')}|{battle.get('startTime','')}|{battle.get('mapName','')}|{sorted(all_heroes)}"
    game_key = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:16]
    out = []
    for team_name, role_key, pick_key in (
        ("red", "redRoles", "redTeam"),
        ("blue", "blueRoles", "blueTeam"),
    ):
        team = data.get(pick_key) or {}
        roles = data.get(role_key) or []
        picks = team.get("pickHeros") or []
        won = bool(team.get("gameResult"))
        for i, role in enumerate(roles[:5]):
            basic = role.get("basicInfo") or {}
            hb = role.get("heroBehavior") or {}
            st = role.get("battleStats") or {}
            hero = picks[i] if i < len(picks) else {}
            uid = basic.get("userId")
            if not uid:
                continue
            out.append({
                "file": path.name,
                "game_key": game_key,
                "team": team_name,
                "camp": int(basic.get("acntCamp") or 0),
                "won": int(won),
                "player_hash": _hash(uid),
                "role_hash": _hash(basic.get("roleId")),
                "hero_id": int(hero.get("heroId") or 0),
                "hero_name": str(hero.get("heroName") or ""),
                "career_win": _num(hb.get("winNum")),
                "career_loss": _num(hb.get("loseNum")),
                "career_win_rate": _pct(hb.get("winRate")),
                "career_avg_score": _num(hb.get("avgScore")),
                "kills": _num(st.get("killCnt")),
                "deaths": _num(st.get("deadCnt")),
                "assists": _num(st.get("assistCnt")),
                "gold": _num(st.get("money")),
                "hero_damage": _num(st.get("totalHeroHurtCnt")),
                "damage_taken": _num(st.get("totalBehurtCnt")),
                "join_rate": _num(st.get("joinGamePercent")),
                "kda": _num(st.get("kda")),
                "mvp": _num(st.get("mvp")),
                "grade": _num(st.get("gradeGame")),
                "master_score": _num(st.get("newMasterMatchScore") or st.get("oldMasterMatchScore")),
                "map": str(battle.get("mapName") or ""),
                "event_time": str(battle.get("dtEventTime") or ""),
            })
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("data/external/camp_player"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/camp_player_roles.parquet"))
    args = ap.parse_args()

    rows = []
    files = list(args.root.glob("*/battle_detail_*.json"))
    for i, path in enumerate(files):
        rows.extend(parse_detail(path))
        if i and i % 500 == 0:
            print(f"parsed {i}/{len(files)} rows={len(rows)}", flush=True)
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no battle details parsed")
    df = df.drop_duplicates(["game_key", "player_hash", "hero_id"], keep="first")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(
        json.dumps(
            {
                "files": len(files),
                "rows": len(df),
                "games": int(df["game_key"].nunique()),
                "players": int(df["player_hash"].nunique()),
                "heroes": int(df["hero_id"].nunique()),
                "out": str(args.out),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
