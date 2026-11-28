"""Resolve the player-signal contradiction: 6-feature/689-game comfort vs 45-feature/3463-game v2.

If the +2.7pp player gain survives on the exact 689-game, Elo-available,
series-split population used by the OutcomeSimulator, then a player-conditioned
simulator IS possible and the series-counterfactual blind spot can be reopened.
If it vanishes, the gain was population-specific and the earlier closure stands.

Usage
-----
    python -I scripts/test_player_signal_on_simulator_pop.py
"""

from __future__ import annotations
import os

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_draft_value_v2_players import build_rows  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"


def main() -> None:
    df, hero_ids, _ = build_rows(
        RAW, ROOT / "data/processed/games.parquet", ROOT / "data/processed/heroes.parquet", "2026-11-01")

    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    # The simulator population is games.parquet rows with Elo. Carry match_id
    # from that frame rather than assuming build_rows kept it.
    keep = games.loc[games["elo_diff_blue"].notna(), ["battle_id", "match_id"]].copy()
    keep["battle_id"] = keep["battle_id"].astype(str)
    keep["match_id"] = keep["match_id"].astype(str)
    df = df.merge(keep.drop_duplicates("battle_id"), on="battle_id", how="inner")
    print(f"[population] n={len(df)}", flush=True)

    # 80/20 series split, matching train_outcome_comfort.py exactly
    order = (df.groupby("battle_id")["date"].min().sort_values().index.tolist())
    cut = int(len(order) * 0.8)
    # use match_id as series key, as the comfort script does
    series_order = df.groupby("match_id")["date"].min().sort_values().index.tolist()
    cut = int(len(series_order) * 0.8)
    tr_ids = set(series_order[:cut]); ca_ids = set(series_order[cut:])
    tr = df["match_id"].isin(tr_ids).to_numpy()
    ca = df["match_id"].isin(ca_ids).to_numpy()
    y = df["y"].to_numpy()
    print(f"[split] train={tr.sum()} calib={ca.sum()} calib_win={y[ca].mean():.3f}", flush=True)

    H = len(hero_ids)
    hidx = {h: i for i, h in enumerate(hero_ids)}
    years = sorted(df["year"].unique()); yi = {v: i for i, v in enumerate(years)}
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            rr.append(i); cc.append(hidx[h]); vv.append(1.0)
        for h in row.picks2:
            rr.append(i); cc.append(H + hidx[h]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + len(years)); vv.append(row.elo / 400.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + 1))
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    mu, sd = player[tr].mean(0), player[tr].std(0); sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd
    blocks = {
        "base": base,
        "base+player": sparse.hstack([base, sparse.csr_matrix(player)], format="csr"),
    }
    for name, X in blocks.items():
        best = None
        for C in (0.003, 0.01, 0.03, 0.1):
            m = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr])
            a = roc_auc_score(y[ca], m.predict_proba(X[ca])[:, 1])
            if best is None or a > best[0]:
                best = (a, C, m)
        _, C, m = best
        p = m.predict_proba(X[ca])[:, 1]
        print(f"[{name:12s}] C={C:g} AUC {roc_auc_score(y[ca], p):.4f} "
              f"Brier {brier_score_loss(y[ca], p):.4f} LL {log_loss(y[ca], p):.4f}", flush=True)


if __name__ == "__main__":
    main()
