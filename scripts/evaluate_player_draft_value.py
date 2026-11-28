"""Train/evaluate a draft-only value model on Camp 2000-2500 player BP.

The local player dataset already has ~2,000 complete games.  This script:

* dedupes complete 20-action battles;
* builds blue/red pick one-hot + Camp ``peak`` hero-meta features
  (win/pick/ban means and blue-red differences);
* optionally adds Camp relation features;
* uses a time-ordered train/val/test split;
* reports test AUC/log-loss and cross-domain AUC on KPL October.

It is a development experiment, not a deployed KPL value model: the player
meta snapshot is 2026-11-07 and overlaps the player-game window.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402


def load_player_games(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["key"] = d["battle_index"].astype(str) + ":" + d["gameSeq"].astype(str)
    counts = d.groupby("key").size()
    d = d[d["key"].isin(set(counts[counts == 20].index))].copy()
    rows = []
    for key, g in d.groupby("key"):
        blue = g[g["team"] == "blue"]
        red = g[g["team"] == "red"]
        bp = blue[blue["kind"] == "pick"]["hero_id"].astype(int).tolist()
        rp = red[red["kind"] == "pick"]["hero_id"].astype(int).tolist()
        if len(bp) != 5 or len(rp) != 5:
            continue
        rows.append(
            {
                "key": key,
                "time": g["battle_time"].iloc[0],
                "blue_win": int(float(g["winCamp"].iloc[0]) == 1),
                "blue_picks": bp,
                "red_picks": rp,
            }
        )
    return pd.DataFrame(rows).sort_values("time").reset_index(drop=True)


def load_meta(path: Path) -> pd.DataFrame:
    meta = pd.read_parquet(path).set_index("hero_id")
    return meta


def build_features(
    df: pd.DataFrame,
    hero_ids: list[int],
    meta: pd.DataFrame,
    counter: np.ndarray | None = None,
    duo: np.ndarray | None = None,
    trio: np.ndarray | None = None,
    segment: str = "peak",
) -> sparse.csr_matrix:
    pos = {int(h): i for i, h in enumerate(hero_ids)}
    idx = {int(h): i for i, h in enumerate(hero_ids)}
    H = len(hero_ids)
    base = sparse.lil_matrix((len(df), 2 * H), dtype=np.float32)
    extra = np.zeros((len(df), 9 + (8 if counter is not None else 0)), dtype=np.float32)

    for i, row in enumerate(df.itertuples(index=False)):
        blue = [int(x) for x in row.blue_picks]
        red = [int(x) for x in row.red_picks]
        for h in blue:
            j = pos.get(h)
            if j is not None:
                base[i, j] = 1.0
        for h in red:
            j = pos.get(h)
            if j is not None:
                base[i, H + j] = 1.0

        vals = []
        for picks in (blue, red):
            arr = meta.reindex(picks)
            vals.extend(
                [
                    arr[f"{segment}_win"].mean(),
                    arr[f"{segment}_pick"].mean(),
                    arr[f"{segment}_ban"].mean(),
                ]
            )
        extra[i, :9] = np.nan_to_num(
            np.asarray(vals + [vals[0] - vals[3], vals[1] - vals[4], vals[2] - vals[5]], dtype=np.float32)
        )

        if counter is not None:
            b = [idx[h] for h in blue if h in idx]
            r = [idx[h] for h in red if h in idx]

            def pair(mat):
                if len(b) < 2:
                    return 0.0
                return float(
                    np.mean([mat[b[a], b[bb]] for a in range(len(b)) for bb in range(a + 1, len(b))])
                )

            def pair_red(mat):
                if len(r) < 2:
                    return 0.0
                return float(
                    np.mean([mat[r[a], r[bb]] for a in range(len(r)) for bb in range(a + 1, len(r))])
                )

            bs = pair(duo) if duo is not None else 0.0
            rs = pair_red(duo) if duo is not None else 0.0
            bt = pair(trio) if trio is not None else 0.0
            rt = pair_red(trio) if trio is not None else 0.0
            cb = float(np.mean(counter[np.ix_(b, r)])) if b and r else 0.0
            cr = float(np.mean(counter[np.ix_(r, b)])) if b and r else 0.0
            extra[i, 9:] = [bs, rs, bs - rs, bt, rt, bt - rt, cb, cr]

    return sparse.hstack([base.tocsr(), sparse.csr_matrix(extra)], format="csr")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--player-bp", type=Path, default=ROOT / "data/processed/player_bp_peak.parquet")
    ap.add_argument("--meta", type=Path, default=ROOT / "data/processed/camp_hero_rank_app_wide.parquet")
    ap.add_argument("--relations", type=Path, default=ROOT / "data/processed/camp_hero_relations_ui.jsonl")
    ap.add_argument("--kpl-games", type=Path, default=ROOT / "data/processed/games.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/player_draft_value.json")
    ap.add_argument("--segment", default="peak")
    args = ap.parse_args()

    df = load_player_games(args.player_bp)
    h = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    hero_ids = sorted(int(x) for x in h["hero_id"].unique())
    name_to_id = dict(zip(h["hero_name"].astype(str), h["hero_id"].astype(int)))
    counter = duo = trio = None
    if args.relations.exists():
        counter, duo, trio, _ = load_relation_matrices(args.relations, hero_ids, name_to_id)
    meta = load_meta(args.meta)

    X = build_features(df, hero_ids, meta, counter, duo, trio, args.segment)
    y = df["blue_win"].to_numpy()
    n = len(df)
    n_test = max(1, int(n * 0.2))
    n_val = max(1, int(n * 0.1))
    train = slice(0, n - n_test - n_val)
    val = slice(n - n_test - n_val, n - n_test)
    test = slice(n - n_test, n)

    best = None
    grid = []
    for c in (0.01, 0.03, 0.1, 0.3):
        model = LogisticRegression(C=c, max_iter=4000)
        model.fit(X[train], y[train])
        p = model.predict_proba(X[val])[:, 1]
        row = {"C": c, "val_auc": float(roc_auc_score(y[val], p)), "val_log_loss": float(log_loss(y[val], p))}
        grid.append(row)
        if best is None or (row["val_auc"], -row["val_log_loss"]) > (best["val_auc"], -best["val_log_loss"]):
            best = row

    model = LogisticRegression(C=best["C"], max_iter=4000)
    model.fit(X[train], y[train])
    p_test = model.predict_proba(X[test])[:, 1]
    result = {
        "games": int(n),
        "complete_games": int(len(df)),
        "train": int(n - n_test - n_val),
        "val": int(n_val),
        "test": int(n_test),
        "best": best,
        "grid": grid,
        "test": {
            "auc": float(roc_auc_score(y[test], p_test)),
            "log_loss": float(log_loss(y[test], p_test)),
            "accuracy": float(((p_test >= 0.5) == y[test]).mean()),
            "mean_pred": float(p_test.mean()),
            "base_rate": float(y[test].mean()),
        },
        "meta_segment": args.segment,
        "relations": counter is not None,
    }

    kpl = pd.read_parquet(args.kpl_games)
    kpl = kpl[
        (kpl["ban_count"] == 5)
        & (kpl["date"] >= "2026-10-01")
        & (kpl["date"] < "2026-11-01")
    ].copy()
    if len(kpl):
        kdf = pd.DataFrame(
            {
                "blue_picks": kpl["picks_blue"],
                "red_picks": kpl["picks_red"],
                "blue_win": kpl["blue_win"].astype(int),
            }
        )
        Xk = build_features(kdf, hero_ids, meta, counter, duo, trio, args.segment)
        pk = model.predict_proba(Xk)[:, 1]
        result["kpl_october"] = {
            "n": int(len(kdf)),
            "auc": float(roc_auc_score(kdf["blue_win"], pk)),
            "log_loss": float(log_loss(kdf["blue_win"], pk)),
            "accuracy": float(((pk >= 0.5) == kdf["blue_win"]).mean()),
        }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[player-value] wrote {args.out}")


if __name__ == "__main__":
    main()
