"""Draft value v2: base + series state + as-of player features.

Extends ``train_draft_value_v1.py`` with the v16 player block (point-in-time
hero pool, top-1/top-3, role match, recent-20-game form), and re-evaluates with
a clean three-way time split + Platt calibration.

Feature blocks (team1 perspective; ``y`` is team1 win, ``picks1``/``bans1``
belong to team1 — ``camp1_is_team1`` is NOT used here):

    base    10 pick one-hots + Elo diff + year
    series  game_no, series-score diff, previous-game result
    player  15 per side + 15 diff (as-of pool share/rank, form, role match)

Evaluation: train < 2026-01, validation 2026-01..07 (C + Platt only),
test 2026-07..11.  Reports AUC / Brier / log loss / ECE and paired bootstrap
deltas vs base.

Usage
-----
    python -I scripts/train_draft_value_v2_players.py
    python -I scripts/train_draft_value_v2_players.py --save-scorer runs/draft_value_v2.npz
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
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402

from train_player_value_asof import POS_ROLE, side_features  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT_JSON = ROOT / "reports/draft_value_v2.json"


def ece(y, p, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum((idx == b).mean() * abs(p[idx == b].mean() - y[idx == b].mean())
                     for b in range(bins) if (idx == b).any()))


def build_rows(raw_path: Path, games_parquet: Path, heroes_parquet: Path, test_end: str):
    heroes = pd.read_parquet(heroes_parquet)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    hero_pos = {h: i for i, h in enumerate(hero_ids)}
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    n_heroes = len(hero_ids)

    games = pd.read_parquet(games_parquet)
    games = games[games["ban_count"] == 5].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year"]].to_dict("index")

    records = []
    with raw_path.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            date = pd.Timestamp(str(g.get("date", "")))
            if date < pd.Timestamp("2024-10-01") or date >= pd.Timestamp(test_end):
                continue
            if str(g.get("battle_id")) not in meta:
                continue
            records.append(g)
    records.sort(key=lambda g: (str(g.get("date", "")), str(g.get("match_id", "")), int(g.get("game_no", 0))))
    print(f"[data] records={len(records)}", flush=True)

    counts: dict[str, Counter] = defaultdict(Counter)
    history: dict[str, list[tuple]] = defaultdict(list)
    rows = []
    for g in records:
        y = g.get("y")
        if y is None:
            continue
        y = float(y)
        m = meta[str(g["battle_id"])]
        players1 = g.get("players1") or []
        players2 = g.get("players2") or []
        p1 = side_features(players1, counts, history, n_heroes, hero_pos, hero_role, None)
        p2 = side_features(players2, counts, history, n_heroes, hero_pos, hero_role, None)
        picks1 = [int(x["hero_id"]) for x in (g.get("picks1") or []) if int(x.get("hero_id", 0)) in hero_pos]
        picks2 = [int(x["hero_id"]) for x in (g.get("picks2") or []) if int(x.get("hero_id", 0)) in hero_pos]
        rows.append({
            "battle_id": str(g["battle_id"]), "date": pd.Timestamp(str(g.get("date", ""))),
            "y": int(y == 1.0), "picks1": picks1, "picks2": picks2,
            "elo": float(m.get("elo_diff") or 0.0), "year": int(m.get("year") or 0),
            "game_no": float(g.get("game_no") or 0),
            "score": float(g.get("series_score1_before") or 0) - float(g.get("series_score2_before") or 0),
            "prev": {"True": 1.0, "False": 0.0, "None": 0.5}.get(str(g.get("prev_game_win1")), 0.5),
            "player": p1 + p2 + [a - b for a, b in zip(p1, p2)],
        })
        for players, won in ((players1, y), (players2, 1.0 - y)):
            total_gold = sum(float(p.get("gold") or 0.0) for p in players) or 1.0
            for p in players[:5]:
                name = str(p.get("name") or "")
                if not name:
                    continue
                hero = int(p.get("hero_id") or 0)
                pos = hero_pos.get(hero)
                if pos is not None:
                    counts[name][pos] += 1
                history[name].append((won, float(p.get("kill_num") or 0.0),
                                      float(p.get("assist_num") or 0.0), float(p.get("death_num") or 0.0),
                                      float(p.get("hurt_to_hero_total_rate") or 0.0),
                                      float(p.get("gold") or 0.0) / total_gold,
                                      pos if pos is not None else -1))
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df, hero_ids, hero_pos


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=RAW)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--train-end", default="2026-01-01")
    ap.add_argument("--val-end", default="2026-07-01")
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--save-scorer", type=Path, default=None)
    args = ap.parse_args()

    df, hero_ids, hero_pos = build_rows(args.raw_games, args.games, args.heroes, args.test_end)
    tr = (df["date"] < args.train_end).to_numpy()
    va = ((df["date"] >= args.train_end) & (df["date"] < args.val_end)).to_numpy()
    te = ((df["date"] >= args.val_end) & (df["date"] < args.test_end)).to_numpy()
    y = df["y"].to_numpy()
    print(f"[split] train={tr.sum()} val={va.sum()} test={te.sum()} test_win={y[te].mean():.3f}", flush=True)

    H = len(hero_ids)
    years = sorted(df["year"].unique())
    yi = {v: i for i, v in enumerate(years)}
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            rr.append(i); cc.append(hero_pos[h]); vv.append(1.0)
        for h in row.picks2:
            rr.append(i); cc.append(H + hero_pos[h]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + len(years)); vv.append(row.elo / 400.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + 1))

    series = df[["game_no", "score", "prev"]].to_numpy(dtype=np.float32)
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    mu, sd = player[tr].mean(0), player[tr].std(0)
    sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd

    blocks = {
        "base": sparse.csr_matrix(base),
        "base+series": sparse.hstack([base, sparse.csr_matrix(series)], format="csr"),
        "base+player": sparse.hstack([base, sparse.csr_matrix(player)], format="csr"),
        "base+series+player": sparse.hstack([base, sparse.csr_matrix(series), sparse.csr_matrix(player)], format="csr"),
    }

    report = {"split": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
              "runs": {}}
    preds = {}
    for name, X in blocks.items():
        best = None
        for C in (0.003, 0.01, 0.03, 0.1, 0.3):
            m = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr])
            p_va = m.predict_proba(X[va])[:, 1]
            auc = roc_auc_score(y[va], p_va)
            if best is None or auc > best[0]:
                best = (auc, C, m, p_va)
        _, C, model, p_va = best
        cal = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), y[va])
        p_te = cal.predict_proba(model.predict_proba(X[te])[:, 1].reshape(-1, 1))[:, 1]
        preds[name] = p_te
        report["runs"][name] = {
            "C": C, "auc": float(roc_auc_score(y[te], p_te)),
            "brier": float(brier_score_loss(y[te], p_te)),
            "log_loss": float(log_loss(y[te], p_te)), "ece": ece(y[te], p_te),
        }
        print(f"[{name:20s}] AUC {report['runs'][name]['auc']:.4f} "
              f"Brier {report['runs'][name]['brier']:.4f} "
              f"LL {report['runs'][name]['log_loss']:.4f} "
              f"ECE {report['runs'][name]['ece']:.3f}", flush=True)

    def paired(a: str, b: str) -> dict:
        rng = np.random.default_rng(0)
        d = []
        for _ in range(2000):
            idx = rng.integers(0, te.sum(), te.sum())
            if len(np.unique(y[te][idx])) < 2:
                continue
            d.append(roc_auc_score(y[te][idx], preds[a][idx]) - roc_auc_score(y[te][idx], preds[b][idx]))
        return {"delta": report["runs"][a]["auc"] - report["runs"][b]["auc"],
                "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}

    report["paired"] = {
        "series_vs_base": paired("base+series", "base"),
        "player_vs_base": paired("base+player", "base"),
        "all_vs_base": paired("base+series+player", "base"),
        "all_vs_series": paired("base+series+player", "base+series"),
    }
    for k, v in report["paired"].items():
        print(f"[{k:16s}] ΔAUC {v['delta']*100:+.2f}pp "
              f"CI [{v['ci95'][0]*100:+.2f},{v['ci95'][1]*100:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")

    if args.save_scorer is not None:
        args.save_scorer.parent.mkdir(parents=True, exist_ok=True)
        # Save the full model would need sparse hstack reconstruction; save coefficients
        # and metadata for the largest block for later interface work.
        model = blocks["base+series+player"]
        m = LogisticRegression(C=report["runs"]["base+series+player"]["C"], max_iter=4000).fit(model[tr], y[tr])
        np.savez_compressed(
            args.save_scorer,
            coef=m.coef_[0].astype(np.float64), intercept=np.asarray(m.intercept_, dtype=np.float64),
            mu=mu.astype(np.float64), sd=sd.astype(np.float64),
            hero_ids=np.asarray(hero_ids, dtype=np.int64), years=np.asarray(years, dtype=np.int64),
        )
        print(f"[save] {args.save_scorer}")


if __name__ == "__main__":
    main()
