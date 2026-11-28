"""Build a normalized player-BP dataset from Camp scraper outputs.

Reads ``data/external/camp_player/<userId>/bp.csv`` plus the latest
``battle_list_*.json`` in each directory, merges winner/peak-score/mode
metadata, filters incomplete drafts, and writes a parquet/CSV.

Privacy: the output contains source player IDs.  It is written under
``data/processed`` (gitignored).  Do not publish the raw IDs; use the
``player_hash`` column for external sharing.

Usage:
    python scripts/build_player_bp_dataset.py
    python scripts/build_player_bp_dataset.py --root data/external/camp_player
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

ROOT_DEFAULT = Path("data/external/camp_player")
PEAK_GLOB = "data/external/camp_peak/peak_*.csv"
OUT_PARQUET = Path("data/processed/player_bp_peak.parquet")
OUT_CSV = Path("data/processed/player_bp_peak.csv")
REPORT = Path("reports/player_bp_validation.json")


def _hash(value: str) -> str:
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:12]


def _load_peak_role_map() -> dict[str, str]:
    files = sorted(Path("data/external/camp_peak").glob("peak_*.csv"))
    if not files:
        return {}
    df = pd.read_csv(files[-1], encoding="utf-8-sig")
    out = {}
    for row in df.itertuples(index=False):
        uid = getattr(row, "userId", None)
        rid = getattr(row, "roleId", None)
        if uid is not None and rid is not None:
            out[str(uid)] = str(rid)
    return out


def _latest_battle_meta(player_dir: Path) -> dict[tuple[str, str, str], dict]:
    files = sorted(player_dir.glob("battle_list_*.json"))
    if not files:
        return {}
    try:
        items = json.loads(files[-1].read_text(encoding="utf-8"))
    except Exception:
        return {}
    meta = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        key = (
            str(item.get("gameSeq") or ""),
            str(item.get("gameSvrId") or ""),
            str(item.get("relaySvrId") or ""),
        )
        meta[key] = item
    return meta


def _validate_game(g: pd.DataFrame) -> list[str]:
    issues = []
    if len(g) != 20:
        issues.append(f"rows={len(g)}")
    if g["hero_id"].nunique() != 20:
        issues.append(f"unique_heroes={g['hero_id'].nunique()}")
    bans = g[g["kind"] == "ban"]
    picks = g[g["kind"] == "pick"]
    if len(bans) != 10:
        issues.append(f"bans={len(bans)}")
    if len(picks) != 10:
        issues.append(f"picks={len(picks)}")
    for team in ("blue", "red"):
        if len(bans[bans["team"] == team]) != 5:
            issues.append(f"{team}_bans={len(bans[bans['team'] == team])}")
        if len(picks[picks["team"] == team]) != 5:
            issues.append(f"{team}_picks={len(picks[picks['team'] == team])}")
    phase_counts = g["phase"].value_counts().to_dict()
    if phase_counts.get("ban1") != 6 or phase_counts.get("ban2") != 4:
        issues.append(f"phases={phase_counts}")
    return issues


def _score_band(score) -> str:
    try:
        s = float(score)
    except (TypeError, ValueError):
        return "unknown"
    lo = int(s // 100 * 100)
    return f"{lo}-{lo + 99}"


def _peak_population() -> pd.DataFrame:
    frames = []
    for path in sorted(Path("data/external/camp_peak").glob("peak_*.csv")):
        try:
            d = pd.read_csv(path, encoding="utf-8-sig")
        except Exception:
            continue
        if d.empty:
            continue
        d["userId"] = d["userId"].astype(str)
        for col, fallback in (("areaType", 0), ("branchType", 0), ("rankDateType", 0)):
            if col not in d:
                d[col] = fallback
        d["_mtime"] = path.stat().st_mtime
        frames.append(d)
    if not frames:
        return pd.DataFrame()
    peak = pd.concat(frames, ignore_index=True).sort_values("_mtime")
    peak = peak.drop_duplicates("userId", keep="last")
    peak["score_band"] = peak["rankScore"].map(_score_band)
    return peak


def _missing_rate() -> float:
    path = Path("data/external/camp_player/_batch_state.json")
    if not path.exists():
        return 0.535
    try:
        players = json.loads(path.read_text(encoding="utf-8")).get("players", {})
    except Exception:
        return 0.535
    statuses = [v.get("status") for v in players.values()]
    denom = sum(statuses.count(x) for x in ("ok", "no_complete_bp", "hidden", "empty"))
    missing = sum(statuses.count(x) for x in ("hidden", "empty"))
    return missing / denom if denom else 0.535


def _sensitivity(combined: pd.DataFrame, missing_rate: float) -> dict:
    peak = _peak_population()
    if peak.empty:
        return {"available": False}
    observed_ids = combined["source_user_id"].astype(str).drop_duplicates()
    obs = pd.DataFrame({"userId": observed_ids})
    cols = ["userId", "rankScore", "areaType", "branchType", "score_band"]
    obs = obs.merge(peak[cols], on="userId", how="left")
    obs["score_band"] = obs["score_band"].fillna("unknown")
    obs["areaType"] = obs["areaType"].fillna(-1).astype(int)
    obs["branchType"] = obs["branchType"].fillna(-1).astype(int)
    target_counts = peak.groupby(["areaType", "branchType", "score_band"]).size()
    observed_counts = obs.groupby(["areaType", "branchType", "score_band"]).size()
    weights = []
    for row in obs.itertuples(index=False):
        key = (int(row.areaType), int(row.branchType), str(row.score_band))
        t = float(target_counts.get(key, 0))
        o = float(observed_counts.get(key, 1))
        weights.append(t / o if t > 0 else 1.0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.mean() if w.mean() > 0 else np.ones_like(w)

    from kplbp.paths import HEROES_PARQUET

    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(x) for x in heroes["hero_id"].dropna().unique())
    picks = combined[combined["kind"] == "pick"].copy()
    picks["source_user_id"] = picks["source_user_id"].astype(str)
    total = picks.groupby("source_user_id").size()
    shares = {}
    for hid in hero_ids:
        counts = picks[picks["hero_id"] == hid].groupby("source_user_id").size()
        shares[hid] = counts.reindex(obs["userId"]).fillna(0).to_numpy() / total.reindex(obs["userId"]).fillna(1).to_numpy()
    unweighted = {hid: float(np.mean(v)) for hid, v in shares.items()}
    weighted = {hid: float(np.average(v, weights=w)) for hid, v in shares.items()}
    delta = {hid: weighted[hid] - unweighted[hid] for hid in hero_ids}
    top = sorted(delta.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10]
    names = {int(r.hero_id): str(r.hero_name) for r in heroes.itertuples(index=False)}
    return {
        "available": True,
        "observed_players": int(obs["userId"].nunique()),
        "target_players": int(peak["userId"].nunique()),
        "observed_segments": int(obs[["areaType", "branchType"]].drop_duplicates().shape[0]),
        "target_segments": int(peak[["areaType", "branchType"]].drop_duplicates().shape[0]),
        "segments_with_observed": int(obs.groupby(["areaType", "branchType"]).size().shape[0]),
        "missing_rate_hidden_empty": float(missing_rate),
        "mean_abs_hero_share_delta": float(np.mean([abs(v) for v in delta.values()])),
        "max_abs_hero_share_delta": float(max(abs(v) for v in delta.values())),
        "top_deltas": [
            {"hero_id": int(h), "hero": names.get(int(h), str(h)), "delta": float(v)}
            for h, v in top
        ],
        "worst_case_bounds_mean_width": float(missing_rate),
        "note": "Observed BP covers only the segments attempted so far; cross-segment weighting cannot recover unobserved segments.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--complete-only", action="store_true", default=True)
    args = parser.parse_args()

    role_map = _load_peak_role_map()
    frames = []
    for player_dir in sorted(args.root.iterdir()):
        bp_path = player_dir / "bp.csv"
        if not bp_path.is_dir() and not bp_path.exists():
            continue
        if not bp_path.exists():
            continue
        df = pd.read_csv(bp_path, encoding="utf-8-sig")
        if df.empty:
            continue
        for col in ("gameSeq", "gameSvr", "relaySvr"):
            if col in df:
                df[col] = df[col].astype(str)
        meta = _latest_battle_meta(player_dir)
        if meta:
            def get(item_key: str, field: str, default=None):
                return meta.get(
                    (
                        str(getattr(row, "gameSeq", "")),
                        str(getattr(row, "gameSvr", "")),
                        str(getattr(row, "relaySvr", "")),
                    ),
                    {},
                ).get(field, default)

            for field in ("winCamp", "AcntCamp", "mapName", "gameresult", "masterScore",
                          "battle_time_text", "battle_time", "battle_ts"):
                if field not in df:
                    df[field] = None
            # row-wise lookup is small (<=60 rows); fine for this dataset size
            for i, row in df.iterrows():
                item = meta.get(
                    (str(row.get("gameSeq")), str(row.get("gameSvr")), str(row.get("relaySvr"))),
                    {},
                )
                df.at[i, "winCamp"] = item.get("winCamp", row.get("winCamp"))
                df.at[i, "AcntCamp"] = item.get("AcntCamp", row.get("AcntCamp"))
                df.at[i, "mapName"] = item.get("mapName", row.get("mapName"))
                df.at[i, "gameresult"] = item.get("gameresult", row.get("gameresult"))
                df.at[i, "masterScore"] = item.get(
                    "newMasterMatchScore", item.get("oldMasterMatchScore")
                )
                df.at[i, "battle_time_text"] = item.get("gametime", row.get("battle_time_text"))
                dt = item.get("dtEventTime")
                ts = None
                if dt not in (None, ""):
                    try:
                        ts = int(float(dt))
                    except (TypeError, ValueError):
                        ts = None
                if ts is not None:
                    df.at[i, "battle_ts"] = ts
                    df.at[i, "battle_time"] = datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()
        df["source_user_id"] = str(player_dir.name)
        if "source_role_id" not in df or df["source_role_id"].isna().all():
            df["source_role_id"] = role_map.get(str(player_dir.name))
        df["player_hash"] = _hash(str(player_dir.name))
        if "bp_complete" in df and args.complete_only:
            df = df[df["bp_complete"].astype(str).str.lower() == "true"]
        if df.empty:
            continue
        df["hero_id"] = pd.to_numeric(df["hero_id"], errors="coerce").astype("Int64")
        if "target_won" not in df or df["target_won"].isna().all():
            def won(row):
                try:
                    return int(str(row.get("winCamp")) == str(row.get("AcntCamp")))
                except Exception:
                    return None

            df["target_won"] = df.apply(won, axis=1)
        frames.append(df)

    if not frames:
        raise SystemExit("no bp.csv found; run scripts/scrape_camp_player.py first")

    combined = pd.concat(frames, ignore_index=True)
    # Keep one row per action.
    key_cols = ["source_user_id", "gameSeq", "gameSvr", "relaySvr", "global_order"]
    combined = combined.drop_duplicates(subset=[c for c in key_cols if c in combined])

    issues: dict[str, list[str]] = {}
    for (uid, seq, gsvr, rsvr), g in combined.groupby(
        ["source_user_id", "gameSeq", "gameSvr", "relaySvr"], dropna=False
    ):
        game_issues = _validate_game(g)
        if game_issues:
            issues[f"{uid}:{seq}"] = game_issues

    stats = {
        "rows": int(len(combined)),
        "games": int(combined.groupby(["source_user_id", "gameSeq", "gameSvr", "relaySvr"]).ngroups),
        "players": int(combined["source_user_id"].nunique()),
        "unique_heroes": int(combined["hero_id"].nunique()),
        "phases": combined["phase"].value_counts().to_dict(),
        "team_kind": {f"{t}/{k}": int(v) for (t, k), v in combined.groupby(["team", "kind"]).size().items()},
        "win_camp": {str(k): int(v) for k, v in combined["winCamp"].value_counts(dropna=False).items()},
        "target_win_rate": float(combined["target_won"].dropna().mean())
        if combined["target_won"].notna().any()
        else None,
        "master_score_min": float(combined["masterScore"].dropna().min())
        if combined["masterScore"].notna().any()
        else None,
        "master_score_max": float(combined["masterScore"].dropna().max())
        if combined["masterScore"].notna().any()
        else None,
        "battle_time_min": str(combined["battle_time"].dropna().min())
        if "battle_time" in combined and combined["battle_time"].notna().any()
        else None,
        "battle_time_max": str(combined["battle_time"].dropna().max())
        if "battle_time" in combined and combined["battle_time"].notna().any()
        else None,
        "validation_issues": issues,
    }

    for col in ("source_user_id", "source_role_id", "gameSeq", "gameSvr", "relaySvr", "winCamp", "AcntCamp"):
        if col in combined.columns:
            combined[col] = combined[col].astype("string")
    if "bp_complete" in combined.columns:
        combined["bp_complete"] = combined["bp_complete"].astype("boolean")
    if "battle_time" in combined.columns:
        combined = combined.sort_values(["battle_time", "source_user_id", "global_order"], na_position="last")
    sensitivity = _sensitivity(combined, missing_rate=_missing_rate())
    stats["sensitivity"] = sensitivity
    Path("reports/player_bp_sensitivity.json").write_text(
        json.dumps(sensitivity, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    OUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(OUT_PARQUET, index=False)
    combined.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
    print(f"[player_bp] wrote {OUT_PARQUET} and {OUT_CSV}")


if __name__ == "__main__":
    main()
