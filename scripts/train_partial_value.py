"""Train a partial-draft KPL value model.

For each game, enumerate states with k1/k2 picks on each side (0..5) and fit
P(team1 wins | current picks, full lineups/player form).  This is the bridge
import os
from the full-5v5 value model to mid-draft candidate reranking.

Split: train < 2026-01-01, test 2026-01-01..2026-11-01.
"""

from __future__ import annotations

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
from train_player_value_asof import side_features, form_vector  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--train-end", default="2026-01-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out", type=Path, default=Path("reports/partial_value.json"))
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    hero_ids = sorted(int(h) for h in json.load(open("data/models/feature_spec_full.json", encoding="utf-8"))["hero_ids"])
    hero_pos = {h: i for i, h in enumerate(hero_ids)}
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    H = len(hero_ids)

    games = pd.read_parquet(args.games)
    games = games[games["ban_count"] == 5].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year"]].to_dict("index")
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
    print("records", len(records), flush=True)

    counts: dict[str, Counter] = defaultdict(Counter)
    history: dict[str, list[tuple]] = defaultdict(list)
    rows = []
    for idx, g in enumerate(records):
        date = pd.Timestamp(str(g.get("date", "")))
        y = g.get("y")
        if y is None:
            continue
        y = float(y)
        p1 = side_features(g.get("players1") or [], counts, history, H, hero_pos, hero_role, None)
        p2 = side_features(g.get("players2") or [], counts, history, H, hero_pos, hero_role, None)
        picks1 = [int(x["hero_id"]) for x in (g.get("picks1") or []) if int(x.get("hero_id", 0)) in hero_pos]
        picks2 = [int(x["hero_id"]) for x in (g.get("picks2") or []) if int(x.get("hero_id", 0)) in hero_pos]
        years = meta[str(g.get("battle_id"))]
        for k1 in range(len(picks1) + 1):
            for k2 in range(len(picks2) + 1):
                rows.append({
                    "battle_id": str(g.get("battle_id")), "date": date, "y": int(y == 1.0),
                    "picks1": picks1[:k1], "picks2": picks2[:k2], "k1": k1, "k2": k2,
                    "elo_diff": float(years.get("elo_diff") or 0.0), "year": int(years.get("year") or 0),
                    "player": p1 + p2 + [a - b for a, b in zip(p1, p2)],
                })
        # update as-of player state after all prefixes of this game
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
        if idx % 500 == 0 and idx:
            print("processed", idx, flush=True)

    df = pd.DataFrame(rows)
    df = df.sort_values(["date", "battle_id", "k1", "k2"]).reset_index(drop=True)
    train_mask = (df["date"] < args.train_end).to_numpy()
    test_mask = ~train_mask
    print("states", len(df), "train", int(train_mask.sum()), "test", int(test_mask.sum()), flush=True)

    years = sorted(df["year"].unique()); yi = {y: i for i, y in enumerate(years)}
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for j in row.picks1:
            rr.append(i); cc.append(hero_pos[j]); vv.append(1.0)
        for j in row.picks2:
            rr.append(i); cc.append(H + hero_pos[j]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + len(years)); vv.append(float(row.elo_diff) / 400.0)
        # counts/phases
        rr.append(i); cc.append(2 * H + len(years) + 1); vv.append(row.k1 / 5.0)
        rr.append(i); cc.append(2 * H + len(years) + 2); vv.append(row.k2 / 5.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + 3))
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
            best = row
            pred = p
    # AUC by number of total picks
    by_total = {}
    total = (df["k1"] + df["k2"]).to_numpy()[test_mask]
    yy = y[test_mask]
    for t in range(0, 11):
        mask = total == t
        if mask.sum() > 20 and len(np.unique(yy[mask])) > 1:
            by_total[str(t)] = {
                "n": int(mask.sum()),
                "auc": float(roc_auc_score(yy[mask], pred[mask])),
                "log_loss": float(log_loss(yy[mask], pred[mask])),
            }
    out = {
        "train_end": args.train_end,
        "test_end": args.test_end,
        "train_states": int(train_mask.sum()),
        "test_states": int(test_mask.sum()),
        "best": best,
        "auc_by_total_picks": by_total,
        "note": "partial rosters; team1 win target; player features as-of; picks are unordered prefixes",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
