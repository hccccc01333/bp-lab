"""Batch-scrape 2000-2500 peak players' public BP records.

Reads the latest peak leaderboard CSV, then for each player:
  * one /game/morebattlelist page
  * up to N 巅峰赛 details in the 2000-2500 master-score range
  * saves raw list/detail JSON and a normalized bp.csv

Rate-limited, checkpointed, resumable.  Stops on auth errors.

Usage:
    python scripts/scrape_camp_batch.py --max-players 20 --max-games-per-player 2 --sleep 3
    # rerun later: already-processed players are skipped via _batch_state.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scrape_camp_player import (  # noqa: E402
    BATTLE_LIST_URL,
    _load_auth_file,
    assign_global_order,
    auth_headers,
    check_auth,
    fetch_detail,
    parse_bp,
    pick_battle_ids,
    post_json,
)
from game_uploader import GameUploader, game_from_rows  # noqa: E402


def load_peak_players(peak_csv: Path | None, peak_dir: Path, rotation: str) -> pd.DataFrame:
    files = [peak_csv] if peak_csv is not None else sorted(peak_dir.glob("peak_*.csv"))
    files = [f for f in files if f.exists()]
    if not files:
        raise SystemExit("no peak CSV; run scripts/scrape_camp_peak.py first")
    frames = []
    for path in files:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        if df.empty:
            continue
        m = re.match(r"peak_(\d+)_(\d+)(?:_(\d))?_", path.name)
        area = int(df["areaType"].iloc[0]) if "areaType" in df and pd.notna(df["areaType"].iloc[0]) else (
            int(m.group(1)) if m else 0
        )
        branch = int(df["branchType"].iloc[0]) if "branchType" in df and pd.notna(df["branchType"].iloc[0]) else (
            int(m.group(2)) if m else 0
        )
        date_type = int(df["rankDateType"].iloc[0]) if "rankDateType" in df and pd.notna(df["rankDateType"].iloc[0]) else (
            int(m.group(3)) if m and m.group(3) else 0
        )
        df["peak_area"] = area
        df["peak_branch"] = branch
        df["peak_date_type"] = date_type
        df["peak_source"] = path.name
        df["_mtime"] = path.stat().st_mtime
        frames.append(df)
    if not frames:
        raise SystemExit("no readable peak CSV")
    players = pd.concat(frames, ignore_index=True)
    players = players.sort_values("_mtime").drop_duplicates(["userId", "roleId"], keep="last")
    for col in ("rankNo", "rankScore"):
        if col in players:
            players[col] = pd.to_numeric(players[col], errors="coerce")
    if rotation == "rank":
        players = players.sort_values("rankScore", ascending=False, na_position="last")
    else:
        # Round-robin by segment so one area/branch cannot exhaust the run.
        groups = []
        for _, g in players.groupby(["peak_area", "peak_branch"], sort=True):
            groups.append(g.sort_values("rankNo", na_position="last").to_dict("records"))
        rows = []
        idx = 0
        while any(idx < len(g) for g in groups):
            for g in groups:
                if idx < len(g):
                    rows.append(g[idx])
            idx += 1
        players = pd.DataFrame(rows)
    return players.reset_index(drop=True)


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"players": {}}


def save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def fetch_list(user_id: str, role_id: str, headers: dict, user_key: str) -> dict:
    body = {
        "lastTime": 0,
        "recommendPrivacy": 0,
        "apiVersion": 5,
        "friendRoleId": str(role_id),
        "isMultiGame": 1,
        "friendUserId": str(user_id),
        "option": 0,
    }
    payload = post_json(BATTLE_LIST_URL, body, headers, user_key=user_key)
    check_auth(payload)
    return payload.get("data") or {}


def _norm_id(value) -> str:
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def battle_key(ids: dict) -> str:
    return f"{_norm_id(ids.get('gameSeq'))}:{_norm_id(ids.get('gameSvr'))}:{_norm_id(ids.get('relaySvr'))}"


def battle_time_fields(ids: dict) -> dict:
    raw = ids.get("dtEventTime")
    ts = None
    if raw not in (None, ""):
        try:
            ts = int(float(raw))
        except (TypeError, ValueError):
            ts = None
    out = {"battle_time_text": ids.get("gametime")}
    if ts is not None:
        out["battle_ts"] = ts
        out["battle_time"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
    return out


def is_peak_in_range(item: dict, min_score: float, max_score: float) -> bool:
    if "巅峰赛" not in str(item.get("mapName") or ""):
        return False
    score = item.get("newMasterMatchScore")
    if score in (None, ""):
        score = item.get("oldMasterMatchScore")
    if score in (None, ""):
        return False
    try:
        score = float(score)
    except (TypeError, ValueError):
        return False
    return min_score <= score <= max_score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--peak-csv", type=Path, default=None)
    parser.add_argument("--peak-dir", type=Path, default=Path("data/external/camp_peak"))
    parser.add_argument("--rotation", choices=["segment", "rank"], default="segment")
    parser.add_argument("--auth-file", type=Path, default=Path(".secrets/camp_auth.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/external/camp_player"))
    parser.add_argument("--max-players", type=int, default=20)
    parser.add_argument("--max-games-per-player", type=int, default=2)
    parser.add_argument("--max-detail-attempts", type=int, default=4)
    parser.add_argument("--max-attempts", type=int, default=30)
    parser.add_argument("--min-master-score", type=float, default=2000)
    parser.add_argument("--max-master-score", type=float, default=2500)
    parser.add_argument("--sleep", type=float, default=3.0)
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--refresh-existing", action="store_true", help="re-fetch existing players and append new games")
    parser.add_argument("--min-refresh-hours", type=float, default=0.0, help="skip players refreshed more recently than this")
    # -- streaming upload to the private BP dataset repo --
    parser.add_argument("--stream-upload", action="store_true",
                        help="upload every crawled game to the private dataset repo immediately")
    parser.add_argument("--push-every", type=int, default=1,
                        help="git push after N games (1 = after every game, as requested)")
    parser.add_argument("--dataset-repo", default=os.environ.get("PEAK_DATA_REPO"),
                        help="private dataset repo URL (or set $PEAK_DATA_REPO); not hard-coded")
    parser.add_argument("--dataset-clone", type=Path,
                        default=Path(__file__).resolve().parents[1].parent / os.environ.get("PEAK_DATA_DIR", "peak_bp_data_local"))
    args = parser.parse_args()

    peak = load_peak_players(args.peak_csv, args.peak_dir, args.rotation)
    if peak.empty:
        raise SystemExit("no peak players")
    peak_path = args.peak_csv or args.peak_dir
    auth = _load_auth_file(args.auth_file)
    user_key = str(auth.get("userKey") or "")
    headers = auth_headers(args.auth_file)
    if not user_key:
        raise SystemExit("auth file lacks userKey; rerun camp_qr_login.py")

    uploader = None
    if args.stream_upload:
        uploader = GameUploader(args.dataset_repo, args.dataset_clone,
                                push_every=args.push_every)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.out_dir / "_batch_state.json"
    state = load_state(state_path)
    processed = state.setdefault("players", {})

    summary = {
        "peak_csv": str(peak_path),
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "players": 0,
        "hidden": 0,
        "empty": 0,
        "games": 0,
        "rows": 0,
        "requests": 0,
        "errors": 0,
    }
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    attempts = 0

    try:
        for row in peak.itertuples(index=False):
            if summary["players"] >= args.max_players:
                break
            if attempts >= args.max_attempts:
                print(f"[batch] reached max-attempts={args.max_attempts}", flush=True)
                break
            uid = str(getattr(row, "userId", ""))
            rid = str(getattr(row, "roleId", ""))
            if not uid or not rid:
                continue
            if uid in processed and not args.refresh_existing:
                continue
            if args.refresh_existing and uid in processed and args.min_refresh_hours > 0:
                last = processed[uid].get("ts")
                if last:
                    try:
                        last_dt = datetime.fromisoformat(last)
                        if datetime.now() - last_dt < timedelta(hours=args.min_refresh_hours):
                            continue
                    except ValueError:
                        pass
            player_dir = args.out_dir / uid
            bp_path = player_dir / "bp.csv"
            existing = None
            existing_keys: set[str] = set()
            if bp_path.exists() and bp_path.stat().st_size > 0:
                try:
                    existing = pd.read_csv(bp_path, encoding="utf-8-sig")
                    for r in existing.itertuples(index=False):
                        existing_keys.add(battle_key({
                            "gameSeq": getattr(r, "gameSeq", ""),
                            "gameSvr": getattr(r, "gameSvr", ""),
                            "relaySvr": getattr(r, "relaySvr", ""),
                        }))
                except Exception:
                    existing = None
            if args.skip_existing and not args.refresh_existing and existing is not None:
                processed[uid] = {"status": "existing", "ts": datetime.now().isoformat(timespec="seconds")}
                save_state(state_path, state)
                continue

            attempts += 1
            print(
                f"[batch] player={uid} role={rid} area={getattr(row, 'peak_area', '?')} "
                f"branch={getattr(row, 'peak_branch', '?')} rank={getattr(row, 'rankNo', '?')} "
                f"score={getattr(row, 'rankScore', '?')}",
                flush=True,
            )
            try:
                data = fetch_list(uid, rid, headers, user_key)
                summary["requests"] += 1
                items = data.get("list") or []
                if not items:
                    processed[uid] = {
                        "status": "hidden" if data.get("invisible") else "empty",
                        "invisible": data.get("invisible"),
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    }
                    if data.get("invisible"):
                        summary["hidden"] += 1
                    else:
                        summary["empty"] += 1
                    print(f"[batch]   status={processed[uid]['status']} invisible={data.get('invisible')}", flush=True)
                    save_state(state_path, state)
                    time.sleep(args.sleep)
                    continue

                player_dir.mkdir(parents=True, exist_ok=True)
                (player_dir / f"battle_list_{stamp}.json").write_text(
                    json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                cand = [
                    item for item in items
                    if is_peak_in_range(item, args.min_master_score, args.max_master_score)
                    and battle_key(pick_battle_ids(item)) not in existing_keys
                ]
                print(f"[batch]   list={len(items)} peak2000-2500={len(cand)}", flush=True)

                all_bp: list[dict] = []
                detail_attempts = 0
                kept = 0
                detail_failures = 0
                for item in cand:
                    if kept >= args.max_games_per_player:
                        break
                    if detail_attempts >= args.max_detail_attempts:
                        break
                    ids = pick_battle_ids(item)
                    payload, url = fetch_detail(item, headers, rid, user_key=user_key)
                    summary["requests"] += 1
                    if payload is None:
                        summary["errors"] += 1
                        detail_failures += 1
                        print(f"[batch]   detail failed: {url}", flush=True)
                        if "-10103" in str(url):
                            processed[uid] = {
                                "status": "detail_hidden",
                                "ts": datetime.now().isoformat(timespec="seconds"),
                            }
                            print("[batch]   detail hidden by player; stop this player", flush=True)
                            break
                        if detail_failures >= 2:
                            print("[batch]   too many detail failures; stop this player", flush=True)
                            break
                        time.sleep(args.sleep)
                        continue
                    detail_attempts += 1
                    (player_dir / f"battle_detail_{detail_attempts:03d}_{stamp}.json").write_text(
                        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    bp = assign_global_order(parse_bp(payload.get("data") or {}))
                    if not bp or not bp[0].get("bp_complete"):
                        print("[batch]   incomplete draft; skipped", flush=True)
                        time.sleep(args.sleep)
                        continue
                    kept += 1
                    for r in bp:
                        target_won = None
                        if ids.get("winCamp") is not None and ids.get("acntCamp") is not None:
                            try:
                                target_won = int(str(ids["winCamp"]) == str(ids["acntCamp"]))
                            except (TypeError, ValueError):
                                target_won = None
                        r.update(
                            {
                                "battle_index": kept,
                                **ids,
                                **battle_time_fields(ids),
                                "source_user_id": uid,
                                "source_role_id": rid,
                                "target_won": target_won,
                            }
                        )
                    all_bp.extend(bp)
                    if uploader is not None:
                        try:
                            uploader.append_game(uid, game_from_rows(bp, uid))
                        except Exception as exc:
                            print(f"[batch] upload failed for game {ids}: {exc}", flush=True)
                    time.sleep(args.sleep)

                if all_bp:
                    df = pd.DataFrame(all_bp)
                    if existing is not None:
                        df = pd.concat([existing, df], ignore_index=True)
                        df = df.drop_duplicates(
                            subset=["source_user_id", "gameSeq", "gameSvr", "relaySvr", "global_order"],
                            keep="last",
                        )
                    df.to_csv(player_dir / "bp.csv", index=False, encoding="utf-8-sig")
                    games = df.groupby(["gameSeq", "gameSvr", "relaySvr"]).ngroups
                    summary["games"] += len(all_bp) // 20
                    summary["rows"] += len(all_bp)
                    processed[uid] = {
                        "status": "ok",
                        "games": int(games),
                        "rows": int(len(df)),
                        "new_games": int(len(all_bp) // 20),
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    }
                    summary["players"] += 1
                    print(f"[batch]   saved total_games={games} new_rows={len(all_bp)} total_rows={len(df)}", flush=True)
                else:
                    processed[uid] = {
                        "status": "no_complete_bp",
                        "ts": datetime.now().isoformat(timespec="seconds"),
                    }
                    print("[batch]   no complete BP", flush=True)
                save_state(state_path, state)
                time.sleep(args.sleep)
            except SystemExit as exc:
                msg = str(exc)
                transient = any(k in msg for k in (
                    "timed out", "timeout", "ERR", "RemoteDisconnected",
                    "ConnectionReset", "Temporary failure",
                ))
                if transient:
                    print(f"[batch] transient network error; retrying after backoff: {msg}", flush=True)
                    save_state(state_path, state)
                    time.sleep(args.sleep * 5)
                    continue
                print(f"[batch] auth/stop: {exc}", flush=True)
                save_state(state_path, state)
                break
            except Exception as exc:
                summary["errors"] += 1
                processed[uid] = {
                    "status": "error",
                    "error": str(exc),
                    "ts": datetime.now().isoformat(timespec="seconds"),
                }
                print(f"[batch] error: {exc}", flush=True)
                save_state(state_path, state)
                time.sleep(args.sleep)
    finally:
        summary["finished_at"] = datetime.now().isoformat(timespec="seconds")
        summary["attempted"] = attempts
        summary["state"] = str(state_path)
        if uploader is not None:
            summary["uploaded_games"] = uploader.count
            try:
                uploader.flush()
            except Exception as exc:
                print(f"[batch] final push failed: {exc}", flush=True)
        Path("reports").mkdir(exist_ok=True)
        Path("reports/camp_batch_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
