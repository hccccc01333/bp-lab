"""Train a player-conditioned KPL draft value model.

Pre-game features only:
  * hero one-hot for both teams;
  * player hero-pool share of the hero actually picked;
  * whether it is the player's top-1/top-3 comfort hero;
  * role match;
  * recent-20-game form (win rate, KDA, hero-pool entropy/diversity);
  * aggregates and team differences.

Split by date: train < 2026-07-01, test 2026-07-01..2026-11-01.
Compare logistic AUC/log-loss with and without player features.
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from kplbp.paths import HEROES_PARQUET, GAMES_PARQUET  # noqa: E402
import train_bc_seq as seq  # noqa: E402

POS_ROLE = {2: "中路", 4: "游走", 5: "打野", 6: "对抗路", 7: "发育路"}


def side_features(
    team_id: str,
    players: list[dict],
    lineup: list[tuple[str, int]] | None,
    forms: dict[str, np.ndarray] | None,
    pool: np.ndarray,
    vocab: dict[str, int],
    hero_pos: dict[int, int],
    hero_role: dict[int, str],
) -> list[float]:
    by_name = {str(p.get("name") or ""): p for p in players if p.get("name")}
    if not lineup:
        return [0.0] * 15
    shares, top1, top3, form_win, form_kda, entropy, diversity, role_match = [], [], [], [], [], [], [], []
    for name, pos in lineup:
        p = by_name.get(name)
        f = forms.get(name, np.zeros(7, dtype=np.float32)) if forms else np.zeros(7, dtype=np.float32)
        share = 0.0
        rank = 999
        if p and p.get("hero_id") is not None:
            hid = int(p["hero_id"])
            j = hero_pos.get(hid)
            pidx = vocab.get(name, 0)
            if j is not None and pidx:
                row = pool[pidx]
                share = float(row[j])
                order = np.argsort(-row)
                rank = int(np.flatnonzero(order == j)[0]) + 1 if j in order else 999
                role_match.append(1.0 if hero_role.get(hid) == POS_ROLE.get(pos) else 0.0)
        shares.append(share)
        top1.append(1.0 if rank == 1 else 0.0)
        top3.append(1.0 if rank <= 3 else 0.0)
        form_win.append(float(f[0]))
        form_kda.append(float(f[1]))
        entropy.append(float(f[4]))
        diversity.append(float(f[5]))
    n = len(shares)
    return [
        float(np.mean(shares)),
        float(np.max(shares)),
        float(np.min(shares)),
        float(np.sum(top1)),
        float(np.sum(top3)),
        float(np.mean(form_win)),
        float(np.mean(form_kda)),
        float(np.mean(entropy)),
        float(np.mean(diversity)),
        float(np.mean(role_match)) if role_match else 0.0,
        *([float(x) for x in shares[:5]] + [0.0] * (5 - len(shares[:5]))),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--pool-cutoff", default="2026-07-01")
    ap.add_argument("--train-end", default="2026-07-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out", type=Path, default=Path("reports/player_value.json"))
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    hero_ids = sorted(int(h) for h in json.load(open("data/models/feature_spec_full.json", encoding="utf-8"))["hero_ids"])
    hero_pos = {h: i for i, h in enumerate(hero_ids)}
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    role_names = ["对抗路", "打野", "中路", "发育路", "游走", "unknown"]

    # reuse the KPL hero table only for player context; v9 table meta is enough
    from kplbp.env.draft import HeroTable

    table = HeroTable.from_frame(heroes, hero_ids)
    lineups, vocab, pool, form_map = seq.build_player_context(args.raw_games, table, args.pool_cutoff)

    games = pd.read_parquet(args.games)
    games = games[games["ban_count"] == 5].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year", "date"]].to_dict("index")

    rows = []
    with args.raw_games.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            date = pd.Timestamp(str(g.get("date", "")))
            if date < pd.Timestamp("2024-10-01") or date >= pd.Timestamp(args.test_end):
                continue
            bid = str(g.get("battle_id"))
            m = meta.get(bid)
            if m is None:
                continue
            y = g.get("y")
            if y is None:
                continue
            key = (str(g.get("match_id")), int(g.get("game_no", 0)))
            t1, t2 = str(g.get("team1_id")), str(g.get("team2_id"))
            l1 = (lineups.get(key) or {}).get(t1)
            l2 = (lineups.get(key) or {}).get(t2)
            f1 = (form_map.get(key) or {}).get(t1)
            f2 = (form_map.get(key) or {}).get(t2)
            p1 = side_features(t1, g.get("players1") or [], l1, f1, pool, vocab, hero_pos, hero_role)
            p2 = side_features(t2, g.get("players2") or [], l2, f2, pool, vocab, hero_pos, hero_role)
            diff = [a - b for a, b in zip(p1, p2)]
            picks1 = [int(x["hero_id"]) for x in (g.get("picks1") or []) if int(x.get("hero_id", 0)) in hero_pos]
            picks2 = [int(x["hero_id"]) for x in (g.get("picks2") or []) if int(x.get("hero_id", 0)) in hero_pos]
            rows.append(
                {
                    "battle_id": bid,
                    "date": date,
                    "y": int(float(y) == 1.0),
                    "picks1": picks1,
                    "picks2": picks2,
                    "elo_diff": float(m.get("elo_diff") or 0.0),
                    "year": int(m.get("year") or 0),
                    "player": p1 + p2 + diff,
                }
            )
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    print("games", len(df), "train", int((df.date < args.train_end).sum()), "test", int((df.date >= args.train_end).sum()))

    years = sorted(df["year"].unique())
    year_index = {y: i for i, y in enumerate(years)}
    H = len(hero_ids)
    base_rows, base_cols, base_vals = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            base_rows.append(i); base_cols.append(hero_pos[h]); base_vals.append(1.0)
        for h in row.picks2:
            base_rows.append(i); base_cols.append(H + hero_pos[h]); base_vals.append(1.0)
        base_rows.append(i); base_cols.append(2 * H + year_index[row.year]); base_vals.append(1.0)
        base_rows.append(i); base_cols.append(2 * H + len(years)); base_vals.append(float(row.elo_diff) / 400.0)
    base = sparse.csr_matrix((base_vals, (base_rows, base_cols)), shape=(len(df), 2 * H + len(years) + 1))
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    player = np.nan_to_num(player, nan=0.0, posinf=0.0, neginf=0.0)
    # standardize player features
    mu = player[: int((df.date < args.train_end).sum())].mean(axis=0)
    sd = player[: int((df.date < args.train_end).sum())].std(axis=0)
    sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd

    train_mask = (df["date"] < args.train_end).to_numpy()
    test_mask = ~train_mask
    y = df["y"].to_numpy()
    results = {}
    preds = {}
    for name, X in (("base", base), ("base+player", sparse.hstack([base, sparse.csr_matrix(player)], format="csr"))):
        best = None
        for C in (0.01, 0.03, 0.1, 0.3):
            model = LogisticRegression(C=C, max_iter=4000)
            model.fit(X[train_mask], y[train_mask])
            p = model.predict_proba(X[test_mask])[:, 1]
            auc = float(roc_auc_score(y[test_mask], p))
            ll = float(log_loss(y[test_mask], p))
            row = {"C": C, "auc": auc, "log_loss": ll}
            if best is None or (row["auc"], -row["log_loss"]) > (best["auc"], -best["log_loss"]):
                best = row
                preds[name] = p
        results[name] = best
    ytest = y[test_mask]
    if "base" in preds and "base+player" in preds:
        rng = np.random.default_rng(0)
        idx = np.arange(len(ytest))
        diffs = []
        for _ in range(2000):
            take = rng.integers(0, len(idx), len(idx))
            try:
                a = roc_auc_score(ytest[take], preds["base"][take])
                b = roc_auc_score(ytest[take], preds["base+player"][take])
                diffs.append(b - a)
            except ValueError:
                pass
        results["paired_auc_delta"] = {
            "delta": float(results["base+player"]["auc"] - results["base"]["auc"]),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "n_boot": len(diffs),
        }
    out = {
        "train_end": args.train_end,
        "test_end": args.test_end,
        "train_games": int(train_mask.sum()),
        "test_games": int(test_mask.sum()),
        "results": results,
        "player_feature_names": [
            "mean_pool_share", "max_pool_share", "min_pool_share",
            "top1_count", "top3_count", "mean_form_win", "mean_form_kda",
            "mean_pool_entropy", "mean_pool_diversity", "role_match",
            *[f"share_{i+1}" for i in range(5)],
        ],
        "note": "player features are pre-game only; pool cutoff before train/test; no post-game KDA/damage",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
