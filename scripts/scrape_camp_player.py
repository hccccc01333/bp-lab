"""Token-gated 王者营地 player battle / BP scraper.

Why a token is required
-----------------------
The public Camp H5 hero-rank endpoint works without login, but the player
battle endpoints return ``-30314 登录态参数不全``:

    POST https://kohcamp.qq.com/game/morebattlelist
    POST https://kohcamp.qq.com/gametoolbox/hero/record/pagedetails

This script therefore reads a Camp login token from environment variables.
It never stores the token, never prints it, and never bypasses authentication.
Use only on public / non-hidden records, at a low request rate, with the
account owner's authorization.

Required environment
--------------------
    CAMP_TOKEN           Camp login token
    CAMP_USER_ID         your Camp user id
    CAMP_ROLE_ID         your in-game role id
    CAMP_GAME_OPEN_ID    your game open id
    CAMP_OPEN_ID         your Camp open id

Optional:
    CAMP_AREA_ID (1=Android QQ, 2=iOS QQ, 3=Android WeChat, 4=iOS WeChat)
    CAMP_GAME_SERVER_ID
    CAMP_CHANNEL_ID
    CAMP_TINKER_ID

Usage
-----
    # list a player's recent battles (friendUserId/friendRoleId are the target)
    python scripts/scrape_camp_player.py \
        --friend-user-id 499569202 --friend-role-id 1925065092 \
        --max-pages 3 --out-dir data/external/camp_player

    # optional: hero-record list
    python scripts/scrape_camp_player.py \
        --mode hero-record --hero-id 525 \
        --friend-open-id <openid> --friend-role-id 1925065092

    # inspect + parse BP for the first N battles
    python scripts/scrape_camp_player.py ... --fetch-details 5         --map-filter 巅峰赛 --min-stars 2000 --max-stars 2500

What you will see
-----------------
The first battle-list response structure is printed (top-level keys and the
first item's keys).  Normal 5v5 detail is ``POST /game/battledetail``; BP is
in ``data.redTeam.pickHeros/banHeros`` and ``data.blueTeam.pickHeros/banHeros``.
The script prints keys, preserves array order, and writes ``bp.csv``.

Output:
    data/external/camp_player/<friendUserId>/battle_list_*.json
    data/external/camp_player/<friendUserId>/battle_detail_*.json
    data/external/camp_player/<friendUserId>/bp.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import os
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from camp_crypto import parse_json_response

BATTLE_LIST_URL = "https://kohcamp.qq.com/game/morebattlelist"
HERO_RECORD_URL = "https://kohcamp.qq.com/gametoolbox/hero/record/pagedetails"
DETAIL_URL = "https://kohcamp.qq.com/game/battledetail"
UA = "okhttp/4.9.1"


def env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _load_auth_file(path: Path | None) -> dict:
    if path is None:
        return {}
    if not path.exists():
        raise SystemExit(f"auth file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    # Accept either a flat object or {"headers": {...}}.
    headers = data.get("headers") if isinstance(data, dict) else None
    if isinstance(headers, dict):
        data = {**data, **headers}
    return data if isinstance(data, dict) else {}


def auth_headers(auth_file: Path | None = None) -> dict[str, str]:
    auth = _load_auth_file(auth_file)
    token = str(auth.get("token") or auth.get("msdkToken") or env("CAMP_TOKEN") or "") or None
    user_id = str(auth.get("userId") or auth.get("user_id") or env("CAMP_USER_ID") or "") or None
    role_id = str(auth.get("roleId") or auth.get("role_id") or env("CAMP_ROLE_ID") or "") or None
    game_open_id = str(auth.get("gameOpenId") or auth.get("game_open_id") or env("CAMP_GAME_OPEN_ID") or "") or None
    open_id = str(auth.get("openId") or auth.get("open_id") or env("CAMP_OPEN_ID") or "") or None
    area_id = str(auth.get("areaId") or env("CAMP_AREA_ID") or "1")
    game_server_id = str(auth.get("gameServerId") or env("CAMP_GAME_SERVER_ID") or "1283")
    channel_id = str(auth.get("cChannelId") or env("CAMP_CHANNEL_ID") or "10002483")
    tinker_id = str(auth.get("tinkerId") or env("CAMP_TINKER_ID") or "2022673205_64_0")
    missing = [
        name
        for name, value in (
            ("CAMP_TOKEN", token),
            ("CAMP_USER_ID", user_id),
            ("CAMP_ROLE_ID", role_id),
            ("CAMP_GAME_OPEN_ID", game_open_id),
            ("CAMP_OPEN_ID", open_id),
        )
        if not value
    ]
    if missing:
        raise SystemExit(
            "缺少营地登录态环境变量: "
            + ", ".join(missing)
            + "\n请设置后重试；脚本不会读取或打印 token。\n"
            "或者提供一条 2000-2500 玩家的营地分享链接，先确认分享页是否公开。"
        )
    return {
        "Content-Type": "application/json",
        "Accept": "application/json, text/plain, */*",
        "User-Agent": UA,
        "Origin": "https://camp.qq.com",
        "Referer": "https://camp.qq.com/",
        "cChannelId": channel_id,
        "cCurrentGameId": "20001",
        "cGameId": "20001",
        "gameId": "20001",
        "gameAreaId": area_id,
        "gameServerId": game_server_id,
        "gameUserSex": "1",
        "tinkerId": tinker_id,
        "userId": user_id or "",
        "gameRoleId": role_id or "",
        "gameOpenId": game_open_id or "",
        "openId": open_id or "",
        "token": token or "",
    }


def post_json(
    url: str,
    body: dict,
    headers: dict[str, str],
    user_key: str = "",
    timeout: int = 20,
) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=headers, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        return parse_json_response(raw, user_key or None)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return parse_json_response(raw, user_key or None)
        except Exception:
            return {"returnCode": str(exc.code), "returnMsg": raw.decode("utf-8", "ignore")[:800]}
    except Exception as exc:  # network/timeout/decrypt
        return {"returnCode": "ERR", "returnMsg": str(exc)}


def check_auth(payload: dict) -> None:
    code = str(payload.get("returnCode"))
    if code == "-30314":
        raise SystemExit(
            "营地返回 -30314：登录态参数不全/已失效。\n"
            "请重新导出有效的 CAMP_TOKEN / CAMP_USER_ID / CAMP_ROLE_ID / openId，"
            "或提供一条可公开访问的玩家分享链接。"
        )
    if code not in ("0", "None"):
        raise SystemExit(f"营地接口失败: {payload}")


def battle_list(
    friend_user_id: str,
    friend_role_id: str,
    headers: dict[str, str],
    max_pages: int,
    sleep: float,
    user_key: str = "",
) -> list[dict]:
    items: list[dict] = []
    last_time = 0
    for page in range(1, max_pages + 1):
        body = {
            "lastTime": last_time,
            "recommendPrivacy": 0,
            "apiVersion": 5,
            "friendRoleId": str(friend_role_id),
            "isMultiGame": 1,
            "friendUserId": str(friend_user_id),
            "option": 0,
        }
        payload = post_json(BATTLE_LIST_URL, body, headers, user_key=user_key)
        check_auth(payload)
        data = payload.get("data") or {}
        batch = data.get("list") or []
        print(
            f"[list] page={page} n={len(batch)} lastTime={data.get('lastTime')} "
            f"hasMore={data.get('hasMore')} data_keys={sorted(data.keys())}"
        )
        if page == 1 and batch:
            print(f"[list] first item keys: {sorted(batch[0].keys())}")
            print(f"[list] first item: {json.dumps(batch[0], ensure_ascii=False)[:1200]}")
        items.extend(batch)
        last_time = data.get("lastTime") or 0
        if not data.get("hasMore"):
            break
        time.sleep(sleep)
    return items


def hero_record_list(
    hero_id: int,
    friend_open_id: str,
    friend_role_id: str,
    headers: dict[str, str],
    max_pages: int,
    sleep: float,
    user_key: str = "",
) -> list[dict]:
    items: list[dict] = []
    last_time = ""
    for page in range(1, max_pages + 1):
        body = {
            "heroid": int(hero_id),
            "toOpenid": friend_open_id,
            "lastTime": last_time,
            "roleId": int(friend_role_id),
            "h5Get": 1,
        }
        payload = post_json(HERO_RECORD_URL, body, headers, user_key=user_key)
        check_auth(payload)
        data = payload.get("data") or {}
        batch = data.get("zjList") or data.get("list") or []
        print(
            f"[hero-record] page={page} n={len(batch)} keys={sorted(data.keys())}"
        )
        if page == 1 and batch:
            print(f"[hero-record] first item: {json.dumps(batch[0], ensure_ascii=False)[:1200]}")
        items.extend(batch)
        if len(batch) < 5:
            break
        last_time = batch[-1].get("dteventtime") or ""
        time.sleep(sleep)
    return items


def pick_battle_ids(item: dict) -> dict:
    """Extract the five-tuple-ish fields from a battle-list item."""
    aliases = {
        "gameSeq": ["gameSeq", "game_seq", "seq", "gameseq"],
        "gameSvr": ["gameSvr", "gameSvrId", "game_svr", "gamesvrentity"],
        "relaySvr": ["relaySvr", "relaySvrId", "relay_svr", "relaysvrentity"],
        "battleId": ["battleId", "battle_id"],
        "pvpType": ["pvpType", "pvp_type"],
        "battleType": ["battleType", "battle_type"],
        "acntCamp": ["AcntCamp", "acntCamp", "camp"],
        "winCamp": ["winCamp", "win_camp"],
        "masterScore": ["newMasterMatchScore", "oldMasterMatchScore", "masterScore"],
        "mapName": ["mapName", "map_name"],
        "gameresult": ["gameresult", "gameResult"],
        "dtEventTime": ["dtEventTime", "dt_event_time", "battleTime", "battle_time"],
        "gametime": ["gametime", "gameTime", "game_time", "startTime", "start_time"],
    }
    out = {}
    for target, keys in aliases.items():
        for key in keys:
            if key in item and item[key] not in (None, ""):
                out[target] = item[key]
                break
    return out


def fetch_detail(
    item: dict, headers: dict[str, str], target_role_id: str, user_key: str = ""
) -> tuple[dict | None, str | None]:
    ids = pick_battle_ids(item)
    if not (ids.get("gameSeq") and ids.get("gameSvr") and ids.get("relaySvr")):
        return None, f"missing ids: {ids}"
    body = {
        "recommendPrivacy": 0,
        "gameSvr": str(ids["gameSvr"]),
        "gameSeq": str(ids["gameSeq"]),
        "targetRoleId": str(target_role_id),
        "relaySvr": str(ids["relaySvr"]),
        "battleType": int(ids.get("battleType") or 0),
    }
    payload = post_json(DETAIL_URL, body, headers, user_key=user_key)
    code = str(payload.get("returnCode"))
    print(f"[detail] {DETAIL_URL} code={code} keys={sorted(payload.keys())[:12]}")
    if code == "-30314":
        raise SystemExit("对局详情接口也需要登录态；请检查 token。")
    if code == "0" and payload.get("data"):
        return payload, DETAIL_URL
    return None, f"battledetail failed: {payload.get('returnMsg')}"


def _finalize_bp(rows: list[dict]) -> list[dict]:
    counts = {
        (team, kind): sum(1 for r in rows if r.get("team") == team and r.get("kind") == kind)
        for team in ("blue", "red")
        for kind in ("pick", "ban")
    }
    complete = all(value == 5 for value in counts.values())
    for r in rows:
        r["bp_complete"] = complete
    print(f"[bp] complete={complete} counts={counts}")
    return rows


def _hero_fields(item: dict) -> tuple:
    return (
        item.get("heroId", item.get("hero_id")),
        item.get("heroName", item.get("hero_name")),
        item.get("heroIcon", item.get("hero_icon")),
    )


def parse_bp(data: dict) -> list[dict]:
    """Parse normal 5v5 BP from ``data.redTeam`` / ``data.blueTeam``.

    From the Camp ``battledetail`` schema (see GitHub references):
      redTeam.pickHeros[] / redTeam.banHeros[]
      blueTeam.pickHeros[] / blueTeam.banHeros[]

    The array order is preserved as the within-phase order.  ``banHeros`` may
    contain more entries than the displayed ``banCnt``; do not truncate it.
    """
    rows: list[dict] = []
    found = False
    for team_key, team_label in (("redTeam", "red"), ("blueTeam", "blue")):
        team = data.get(team_key) or {}
        if not isinstance(team, dict):
            continue
        for field, kind in (("pickHeros", "pick"), ("banHeros", "ban")):
            heroes = team.get(field)
            if not isinstance(heroes, list):
                continue
            found = True
            print(f"[bp] {team_key}.{field} n={len(heroes)}")
            for i, hero in enumerate(heroes):
                if not isinstance(hero, dict):
                    continue
                hid, hname, hicon = _hero_fields(hero)
                rows.append(
                    {
                        "team": team_label,
                        "kind": kind,
                        "order": i,
                        "hero_id": hid,
                        "hero_name": hname,
                        "hero_icon": hicon,
                        "team_ban_cnt": team.get("banCnt"),
                        "team_pick_cnt": team.get("pickCnt"),
                    }
                )
    if found:
        return _finalize_bp(rows)

    for key in ("bp_list", "bpList", "battleBpList"):
        bp = data.get(key)
        if isinstance(bp, list):
            print(f"[bp] fallback key={key} n={len(bp)}")
            for i, item in enumerate(bp):
                rows.append(
                    {
                        "team": "blue" if item.get("camp") == 1 else "red",
                        "kind": "ban" if item.get("is_ban_or_pick") == 0 else "pick",
                        "order": i,
                        "hero_id": item.get("hero_id", item.get("heroId")),
                        "hero_name": item.get("hero_name", item.get("heroName")),
                        "hero_icon": item.get("hero_icon", item.get("heroIcon")),
                        "team_ban_cnt": None,
                        "team_pick_cnt": None,
                    }
                )
            return _finalize_bp(rows)
    print(f"[bp] no known BP fields; top keys={sorted(data.keys())[:30]}")
    red = data.get("redTeam")
    print(f"[bp] redTeam keys={list(red.keys()) if isinstance(red, dict) else None}")
    return _finalize_bp(rows)

def assign_global_order(rows: list[dict], ban_phase1: int | None = None) -> list[dict]:
    """Interleave per-team ordered hero lists into a global BP sequence.

    ``battledetail`` stores each team's picks/bans in within-team order but
    not the global interleaving.  The 2000-2500 5v5 mode uses 3 first-phase
    bans per team (``banCnt=3``) and 2 second-phase bans; picks follow
    1-2-2-1 then 1-2-1.  Use ``ban_phase1`` to override if the mode differs.
    """
    if not rows:
        return rows
    by: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        by.setdefault((row.get("team"), row.get("kind")), []).append(row)
    for group in by.values():
        group.sort(key=lambda x: x.get("order", 0))

    blue_bans = by.get(("blue", "ban"), [])
    red_bans = by.get(("red", "ban"), [])
    n_ban = min(len(blue_bans), len(red_bans))
    if ban_phase1 is None:
        observed = None
        for row in rows:
            value = row.get("team_ban_cnt")
            if value is not None:
                try:
                    observed = int(value)
                    break
                except (TypeError, ValueError):
                    pass
        ban_phase1 = observed if observed is not None else 2
    ban_phase1 = max(1, min(int(ban_phase1), max(1, n_ban)))

    seq: list[tuple[str, str, int]] = []
    for i in range(ban_phase1):
        seq.append(("blue", "ban", i))
        seq.append(("red", "ban", i))
    for team, idx in (("blue", 0), ("red", 0), ("red", 1), ("blue", 1), ("blue", 2), ("red", 2)):
        seq.append((team, "pick", idx))
    for i in range(ban_phase1, n_ban):
        seq.append(("red", "ban", i))
        seq.append(("blue", "ban", i))
    for team, idx in (("red", 3), ("blue", 3), ("blue", 4), ("red", 4)):
        seq.append((team, "pick", idx))

    out: list[dict] = []
    used: set[tuple[str, str, int]] = set()
    for gi, (team, kind, idx) in enumerate(seq):
        group = by.get((team, kind), [])
        if idx >= len(group):
            continue
        row = dict(group[idx])
        row["global_order"] = gi
        if kind == "ban":
            row["phase"] = "ban1" if idx < ban_phase1 else "ban2"
        else:
            row["phase"] = "pick1" if idx < 3 else "pick2"
        out.append(row)
        used.add((team, kind, idx))
    for (team, kind), group in by.items():
        for idx, row in enumerate(group):
            if (team, kind, idx) in used:
                continue
            row = dict(row)
            row["global_order"] = len(seq) + len(out)
            row["phase"] = "unmapped"
            out.append(row)
    return out



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["battle-list", "hero-record"], default="battle-list")
    parser.add_argument("--friend-user-id", default=None)
    parser.add_argument("--friend-role-id", default=None)
    parser.add_argument("--friend-open-id", default=None)
    parser.add_argument("--hero-id", type=int, default=525)
    parser.add_argument("--max-pages", type=int, default=3)
    parser.add_argument("--fetch-details", type=int, default=0, help="fetch detail for first N battles")
    parser.add_argument("--map-filter", default="巅峰赛", help="substring filter on mapName; empty = all")
    parser.add_argument("--min-stars", type=float, default=0.0)
    parser.add_argument("--max-stars", type=float, default=99999.0)
    parser.add_argument("--min-master-score", type=float, default=0.0)
    parser.add_argument("--max-master-score", type=float, default=99999.0)
    parser.add_argument("--ban-phase1", type=int, default=-1, help="-1 = auto from banCnt")
    parser.add_argument("--complete-only", action="store_true", help="skip games with incomplete 5+5 bans/picks")
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/external/camp_player"))
    parser.add_argument(
        "--auth-file",
        type=Path,
        default=None,
        help="local JSON with your own Camp token/headers (gitignored; never commit)",
    )
    args = parser.parse_args()

    headers = auth_headers(args.auth_file)
    auth_data = _load_auth_file(args.auth_file) if args.auth_file else {}
    user_key = str(auth_data.get("userKey") or os.environ.get("CAMP_USER_KEY") or "")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir / str(args.friend_user_id or "unknown")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "battle-list":
        if not (args.friend_user_id and args.friend_role_id):
            raise SystemExit("battle-list 模式需要 --friend-user-id 和 --friend-role-id")
        items = battle_list(
            args.friend_user_id,
            args.friend_role_id,
            headers,
            args.max_pages,
            args.sleep,
            user_key=user_key,
        )
    else:
        if not (args.friend_open_id and args.friend_role_id):
            raise SystemExit("hero-record 模式需要 --friend-open-id 和 --friend-role-id")
        items = hero_record_list(
            args.hero_id,
            args.friend_open_id,
            args.friend_role_id,
            headers,
            args.max_pages,
            args.sleep,
            user_key=user_key,
        )

    (out_dir / f"battle_list_{stamp}.json").write_text(
        json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[save] {out_dir / f'battle_list_{stamp}.json'} n={len(items)}")

    if args.fetch_details and items:
        def keep(item: dict) -> bool:
            map_name = str(item.get("mapName") or "")
            if args.map_filter and args.map_filter not in map_name:
                return False
            master = item.get("newMasterMatchScore")
            if master in (None, ""):
                master = item.get("oldMasterMatchScore")
            if master not in (None, ""):
                try:
                    score = float(master)
                except (TypeError, ValueError):
                    score = None
                if score is not None:
                    return args.min_master_score <= score <= args.max_master_score
            try:
                stars = float(item.get("stars") or 0)
            except (TypeError, ValueError):
                stars = 0.0
            return args.min_stars <= stars <= args.max_stars

        filtered = [x for x in items if keep(x)]
        print(
            f"[filter] map~={args.map_filter!r} "
            f"master=[{args.min_master_score},{args.max_master_score}] "
            f"stars=[{args.min_stars},{args.max_stars}] "
            f"kept={len(filtered)}/{len(items)}"
        )
        all_bp: list[dict] = []
        for idx, item in enumerate(filtered[: args.fetch_details]):
            ids = pick_battle_ids(item)
            print(f"[detail] {idx + 1}/{args.fetch_details} ids={ids}")
            payload, url = fetch_detail(item, headers, args.friend_role_id, user_key=user_key)
            if payload is None:
                print(f"[detail] failed: {url}")
                continue
            (out_dir / f"battle_detail_{idx + 1:03d}_{stamp}.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            bp = assign_global_order(
                parse_bp(payload.get("data") or {}),
                args.ban_phase1 if args.ban_phase1 >= 0 else None,
            )
            if args.complete_only and (not bp or not bp[0].get("bp_complete")):
                print("[bp] incomplete draft; skipped")
                continue
            for row in bp:
                target_won = None
                if ids.get("winCamp") is not None and ids.get("acntCamp") is not None:
                    try:
                        target_won = int(str(ids["winCamp"]) == str(ids["acntCamp"]))
                    except (TypeError, ValueError):
                        target_won = None
                row.update(
                    {
                        "battle_index": idx + 1,
                        **ids,
                        "source_user_id": args.friend_user_id,
                        "source_role_id": args.friend_role_id,
                        "target_won": target_won,
                    }
                )
                all_bp.append(row)
            time.sleep(args.sleep)
        if all_bp:
            import pandas as pd

            df = pd.DataFrame(all_bp)
            df.to_csv(out_dir / "bp.csv", index=False, encoding="utf-8-sig")
            print(f"[bp] wrote {out_dir / 'bp.csv'} rows={len(df)}")
        else:
            print("[bp] no BP rows parsed; share the raw battle_detail keys to extend the parser")


if __name__ == "__main__":
    main()
