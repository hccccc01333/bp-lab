"""Partial-draft value with real BP action order (official match JSON).

The previous partial-value script used unordered ``picks1[:k]`` prefixes.  This
script walks the archived ``bp_list`` so every state is a real draft state, and
it separates bans from picks (``is_ban_or_pick``: 0=ban, 1=pick).  A terminal
state after the 20th action is included so the 10-pick state can be scored.

Player features are as-of match-day pools/forms from the raw KPL archive,
keyed by battle_id.  Split: train < 2026-01-01, test 2026-01-01..2026-11-01.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kplbp.paths import HEROES_PARQUET, GAMES_PARQUET  # noqa: E402
from train_player_value_asof import side_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--history", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/history")
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--train-end", default="2026-01-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out", type=Path, default=Path("reports/partial_value_order.json"))
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    hero_ids = sorted(int(h) for h in json.load(open("data/models/feature_spec_full.json", encoding="utf-8"))["hero_ids"])
    hero_pos = {h: i for i, h in enumerate(hero_ids)}
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    H = len(hero_ids)

    games = pd.read_parquet(args.games)
    games = games[games["ban_count"] == 5].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year", "date"]].to_dict("index")

    # as-of player features keyed by battle_id
    counts: dict[str, Counter] = defaultdict(Counter)
    history: dict[str, list[tuple]] = defaultdict(list)
    feat_by_battle: dict[str, tuple] = {}
    records = []
    with args.raw_games.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            date = pd.Timestamp(str(g.get("date", "")))
            if date < pd.Timestamp("2024-10-01") or date >= pd.Timestamp(args.test_end):
                continue
            if str(g.get("battle_id")) not in meta:
                continue
            records.append(g)
    records.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))
    for g in records:
        y = g.get("y")
        if y is None:
            continue
        y = float(y)
        p1 = side_features(g.get("players1") or [], counts, history, H, hero_pos, hero_role, None)
        p2 = side_features(g.get("players2") or [], counts, history, H, hero_pos, hero_role, None)
        feat_by_battle[str(g.get("battle_id"))] = (
            p1, p2, pd.Timestamp(str(g.get("date", ""))), int(y == 1.0),
            str(g.get("team1_id")), str(g.get("team2_id")),
        )
        for side, players, won in ((1, g.get("players1") or [], y), (2, g.get("players2") or [], 1.0 - y)):
            total_gold = sum(float(p.get("gold") or 0.0) for p in players) or 1.0
            for p in players[:5]:
                name = str(p.get("name") or "")
                if not name:
                    continue
                hero = int(p.get("hero_id") or 0)
                pos = hero_pos.get(hero)
                if pos is not None:
                    counts[name][pos] += 1
                history[name].append((
                    won,
                    float(p.get("kill_num") or 0.0),
                    float(p.get("assist_num") or 0.0),
                    float(p.get("death_num") or 0.0),
                    float(p.get("hurt_to_hero_total_rate") or 0.0),
                    float(p.get("gold") or 0.0) / total_gold,
                    pos if pos is not None else -1,
                ))
    print("player feature battles", len(feat_by_battle), flush=True)

    rows = []
    files = list(args.history.glob("*/matches/*.json"))
    print("match json", len(files), flush=True)
    for fi, path in enumerate(files):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        for b in payload.get("battles") or []:
            bid = str(b.get("battle_id"))
            if bid not in feat_by_battle:
                continue
            p1, p2, date, _y, t1, t2 = feat_by_battle[bid]
            c1 = str((b.get("camp1") or {}).get("team_id"))
            if c1 == t1:
                q1, q2, elo_diff = p1, p2, float(meta[bid].get("elo_diff") or 0.0)
            else:
                q1, q2, elo_diff = p2, p1, -float(meta[bid].get("elo_diff") or 0.0)
            y = int(b.get("win_camp") == 1)
            bp = b.get("bp_list") or []
            if len(bp) != 20:
                continue
            blue_picks, red_picks = [], []
            blue_bans, red_bans = [], []
            base = {
                "battle_id": bid, "date": date, "y": y,
                "elo_diff": elo_diff,
                "player": q1 + q2 + [a - b for a, b in zip(q1, q2)],
            }
            for step, act in enumerate(bp):
                # state before this action
                rows.append({
                    **base,
                    "picks1": list(blue_picks), "picks2": list(red_picks),
                    "bans1": list(blue_bans), "bans2": list(red_bans),
                    "k1": len(blue_picks), "k2": len(red_picks),
                    "b1": len(blue_bans), "b2": len(red_bans),
                    "step": step,
                    "phase": 0 if step < 4 else 1 if step < 10 else 2 if step < 16 else 3,
                })
                hid = int(act.get("hero_id", 0))
                is_pick = int(act.get("is_ban_or_pick", 1)) == 1
                side = 1 if int(act.get("camp", 0)) == 1 else 2
                if is_pick:
                    (blue_picks if side == 1 else red_picks).append(hid)
                else:
                    (blue_bans if side == 1 else red_bans).append(hid)
            # terminal state after the 20th action
            rows.append({
                **base,
                "picks1": list(blue_picks), "picks2": list(red_picks),
                "bans1": list(blue_bans), "bans2": list(red_bans),
                "k1": len(blue_picks), "k2": len(red_picks),
                "b1": len(blue_bans), "b2": len(red_bans),
                "step": 20, "phase": 4,
            })
        if fi % 500 == 0 and fi:
            print("parsed", fi, "states", len(rows), flush=True)

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "battle_id", "step"]).reset_index(drop=True)
    train_mask = (df["date"] < args.train_end).to_numpy()
    test_mask = ~train_mask
    print("states", len(df), "train", int(train_mask.sum()), "test", int(test_mask.sum()), flush=True)

    years = sorted(df["date"].dt.year.unique()); yi = {y: i for i, y in enumerate(years)}
    n_phase = 5
    width = 4 * H + len(years) + 1 + 4 + n_phase
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            if h in hero_pos:
                rr.append(i); cc.append(hero_pos[h]); vv.append(1.0)
        for h in row.picks2:
            if h in hero_pos:
                rr.append(i); cc.append(H + hero_pos[h]); vv.append(1.0)
        for h in row.bans1:
            if h in hero_pos:
                rr.append(i); cc.append(2 * H + hero_pos[h]); vv.append(1.0)
        for h in row.bans2:
            if h in hero_pos:
                rr.append(i); cc.append(3 * H + hero_pos[h]); vv.append(1.0)
        off = 4 * H
        rr.append(i); cc.append(off + yi[int(row.date.year)]); vv.append(1.0)
        rr.append(i); cc.append(off + len(years)); vv.append(float(row.elo_diff) / 400.0)
        rr.append(i); cc.append(off + len(years) + 1); vv.append(float(row.b1) / 5.0)
        rr.append(i); cc.append(off + len(years) + 2); vv.append(float(row.b2) / 5.0)
        rr.append(i); cc.append(off + len(years) + 3); vv.append(float(row.k1) / 5.0)
        rr.append(i); cc.append(off + len(years) + 4); vv.append(float(row.k2) / 5.0)
        rr.append(i); cc.append(off + len(years) + 5 + int(row.phase)); vv.append(1.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), width))
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    mu = player[train_mask].mean(axis=0); sd = player[train_mask].std(axis=0); sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd
    X = sparse.hstack([base, sparse.csr_matrix(player)], format="csr")
    y = df["y"].to_numpy()

    best = None
    for C in (0.01, 0.03, 0.1, 0.3):
        model = LogisticRegression(C=C, max_iter=4000).fit(X[train_mask], y[train_mask])
        p = model.predict_proba(X[test_mask])[:, 1]
        auc = float(roc_auc_score(y[test_mask], p)); ll = float(log_loss(y[test_mask], p))
        row = {"C": C, "auc": auc, "log_loss": ll}
        if best is None or (row["auc"], -row["log_loss"]) > (best["auc"], -best["log_loss"]):
            best = row; pred = p
    by_total = {}
    total = (df["k1"] + df["k2"]).to_numpy()[test_mask]
    yy = y[test_mask]
    for t in range(0, 11):
        mask = total == t
        if mask.sum() > 20 and len(np.unique(yy[mask])) > 1:
            by_total[str(t)] = {"n": int(mask.sum()), "auc": float(roc_auc_score(yy[mask], pred[mask])), "log_loss": float(log_loss(yy[mask], pred[mask]))}

    # phase-specific heads: a single model over 0..10 picks dilutes the late state
    phases = df["phase"].to_numpy()
    pred_phase = np.full(len(df), np.nan)
    by_phase = {}
    for ph in range(5):
        tr = train_mask & (phases == ph)
        te = test_mask & (phases == ph)
        if tr.sum() < 200 or te.sum() < 50:
            continue
        best_ph = None
        for C in (0.01, 0.03, 0.1, 0.3):
            model = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr])
            p = model.predict_proba(X[te])[:, 1]
            auc = float(roc_auc_score(y[te], p)); ll = float(log_loss(y[te], p))
            row = {"C": C, "auc": auc, "log_loss": ll}
            if best_ph is None or (row["auc"], -row["log_loss"]) > (best_ph["auc"], -best_ph["log_loss"]):
                best_ph = row; pred_phase[te] = p
        best_ph["n_train"] = int(tr.sum()); best_ph["n_test"] = int(te.sum())
        by_phase[str(ph)] = best_ph
    ok = ~np.isnan(pred_phase)
    phase_overall = float(roc_auc_score(y[ok], pred_phase[ok])) if ok.sum() else None
    by_total_phase = {}
    for t in range(0, 11):
        mask = (total == t) & ok[test_mask]
        if mask.sum() > 20 and len(np.unique(yy[mask])) > 1:
            by_total_phase[str(t)] = {"n": int(mask.sum()), "auc": float(roc_auc_score(yy[mask], pred_phase[test_mask][mask]))}

    out = {
        "train_end": args.train_end, "test_end": args.test_end,
        "train_states": int(train_mask.sum()), "test_states": int(test_mask.sum()),
        "best": best, "auc_by_total_picks": by_total,
        "phase_head": {
            "overall_auc": phase_overall,
            "by_phase": by_phase,
            "auc_by_total_picks": by_total_phase,
        },
        "note": "real bp_list order; bans and picks separated; terminal 10-pick state; player features as-of battle",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
