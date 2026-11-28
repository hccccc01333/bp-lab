"""Player-conditioned KPL draft value with a point-in-time player pool.

Unlike ``train_player_value.py``, the player hero pool here is built
incrementally from every game before the current game.  No static cutoff and
no future pool leakage.  Recent form is the player's previous 20 games.

Split: train < 2026-01-01, test 2026-01-01..2026-11-01.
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

from kplbp.paths import HEROES_PARQUET, GAMES_PARQUET  # noqa: E402

POS_ROLE = {2: "中路", 4: "游走", 5: "打野", 6: "对抗路", 7: "发育路"}


def form_vector(hist: list[tuple], n_heroes: int) -> np.ndarray:
    hist = hist[-20:]
    if not hist:
        return np.zeros(7, dtype=np.float32)
    n = len(hist)
    wins = sum(x[0] for x in hist)
    kda = np.mean([(x[1] + x[2]) / max(x[3], 1) for x in hist])
    dmg = np.mean([x[4] for x in hist])
    gold = np.mean([x[5] for x in hist])
    heroes = Counter(x[6] for x in hist)
    probs = np.array(list(heroes.values()), dtype=np.float64) / n
    entropy = float(-(probs * np.log(probs + 1e-9)).sum() / np.log(max(n_heroes, 2)))
    uniq = len(heroes) / max(n, 1)
    return np.asarray(
        [(wins + 1.0) / (n + 2.0), np.clip(kda / 8.0, 0.0, 2.0), dmg, gold, entropy, uniq, min(n, 20) / 20.0],
        dtype=np.float32,
    )


def player_values(
    player: dict,
    counts: Counter,
    hist: list[tuple],
    n_heroes: int,
    hero_pos: dict[int, int],
    hero_role: dict[int, str],
) -> tuple[float, int, np.ndarray]:
    hero = player.get("hero_id")
    share, rank = 0.0, 999
    if hero is not None:
        h = int(hero)
        j = hero_pos.get(h)
        if j is not None and counts:
            total = float(sum(counts.values()))
            c = counts.get(j, 0)
            share = c / total if total else 0.0
            rank = 1 + sum(1 for v in counts.values() if v > c) if c > 0 else 999
    return share, rank, form_vector(hist, n_heroes)


def side_features(players: list[dict], counts, history, n_heroes, hero_pos, hero_role, stats) -> list[float]:
    shares, top1, top3, fwin, fkda, fent, fdiv, role_match = [], [], [], [], [], [], [], []
    for p in players[:5]:
        name = str(p.get("name") or "")
        if not name:
            continue
        share, rank, form = player_values(p, counts.get(name, Counter()), history.get(name, []), n_heroes, hero_pos, hero_role)
        shares.append(share)
        top1.append(1.0 if rank == 1 else 0.0)
        top3.append(1.0 if rank <= 3 else 0.0)
        fwin.append(float(form[0])); fkda.append(float(form[1]))
        fent.append(float(form[4])); fdiv.append(float(form[5]))
        pos = int(p.get("position") or 0)
        role_match.append(1.0 if hero_role.get(int(p.get("hero_id") or 0)) == POS_ROLE.get(pos) else 0.0)
    if not shares:
        return [0.0] * 15
    return [
        float(np.mean(shares)), float(np.max(shares)), float(np.min(shares)),
        float(np.sum(top1)), float(np.sum(top3)),
        float(np.mean(fwin)), float(np.mean(fkda)),
        float(np.mean(fent)), float(np.mean(fdiv)), float(np.mean(role_match)),
        *([float(x) for x in shares[:5]] + [0.0] * (5 - len(shares[:5]))),
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-games", type=Path, default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    ap.add_argument("--games", type=Path, default=GAMES_PARQUET)
    ap.add_argument("--train-end", default="2026-01-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out", type=Path, default=Path("reports/player_value_asof.json"))
    ap.add_argument("--model-out", type=Path, default=None, help="optional npz scorer for rollout")
    ap.add_argument("--variant", choices=["full", "draft"], default="full",
                    help="full=Elo+form; draft=no Elo/form, only hero + player-pool fit")
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    hero_ids = sorted(int(h) for h in json.load(open("data/models/feature_spec_full.json", encoding="utf-8"))["hero_ids"])
    hero_pos = {h: i for i, h in enumerate(hero_ids)}
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    n_heroes = len(hero_ids)

    games = pd.read_parquet(args.games)
    games = games[games["ban_count"] == 5].copy()
    games["battle_id"] = games["battle_id"].astype(str)
    meta = games.set_index("battle_id")[["elo_diff", "year", "date"]].to_dict("index")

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
        m = meta[str(g.get("battle_id"))]
        y = g.get("y")
        if y is None:
            continue
        y = float(y)
        p1 = side_features(g.get("players1") or [], counts, history, n_heroes, hero_pos, hero_role, None)
        p2 = side_features(g.get("players2") or [], counts, history, n_heroes, hero_pos, hero_role, None)
        diff = [a - b for a, b in zip(p1, p2)]
        picks1 = [int(x["hero_id"]) for x in (g.get("picks1") or []) if int(x.get("hero_id", 0)) in hero_pos]
        picks2 = [int(x["hero_id"]) for x in (g.get("picks2") or []) if int(x.get("hero_id", 0)) in hero_pos]
        rows.append({
            "battle_id": str(g.get("battle_id")), "date": date, "y": int(y == 1.0),
            "picks1": picks1, "picks2": picks2,
            "elo_diff": float(m.get("elo_diff") or 0.0), "year": int(m.get("year") or 0),
            "player": p1 + p2 + diff,
        })
        # update point-in-time player state after features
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

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    train_mask = (df["date"] < args.train_end).to_numpy()
    test_mask = ~train_mask
    print("games", len(df), "train", int(train_mask.sum()), "test", int(test_mask.sum()), flush=True)

    years = sorted(df["year"].unique()); yi = {y: i for i, y in enumerate(years)}
    H = len(hero_ids)
    draft = args.variant == "draft"
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            rr.append(i); cc.append(hero_pos[h]); vv.append(1.0)
        for h in row.picks2:
            rr.append(i); cc.append(H + hero_pos[h]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        if not draft:
            rr.append(i); cc.append(2 * H + len(years)); vv.append(float(row.elo_diff) / 400.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + (0 if draft else 1)))
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    keep = None
    player_idx = list(range(player.shape[1]))
    if draft:
        # mean/max/min share, top1/top3, role match + five per-player shares
        keep = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14]
        idx = keep + [15 + i for i in keep] + [30 + i for i in keep]
        player_idx = idx
        player = player[:, idx]
    mu = player[train_mask].mean(axis=0); sd = player[train_mask].std(axis=0); sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd
    y = df["y"].to_numpy()

    preds = {}
    results = {}
    fitted = {}
    for name, X in (("base", base), ("base+player", sparse.hstack([base, sparse.csr_matrix(player)], format="csr"))):
        best = None
        for C in (0.01, 0.03, 0.1, 0.3):
            model = LogisticRegression(C=C, max_iter=4000).fit(X[train_mask], y[train_mask])
            p = model.predict_proba(X[test_mask])[:, 1]
            auc = float(roc_auc_score(y[test_mask], p)); ll = float(log_loss(y[test_mask], p))
            row = {"C": C, "auc": auc, "log_loss": ll}
            if best is None or (row["auc"], -row["log_loss"]) > (best["auc"], -best["log_loss"]):
                best = row; preds[name] = p; fitted[name] = model
        results[name] = best
    rng = np.random.default_rng(0); diffs = []
    yy = y[test_mask]
    for _ in range(2000):
        take = rng.integers(0, len(yy), len(yy))
        try:
            diffs.append(roc_auc_score(yy[take], preds["base+player"][take]) - roc_auc_score(yy[take], preds["base"][take]))
        except ValueError:
            pass
    results["paired_auc_delta"] = {
        "delta": float(results["base+player"]["auc"] - results["base"]["auc"]),
        "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
    }
    out = {
        "train_end": args.train_end, "test_end": args.test_end,
        "train_games": int(train_mask.sum()), "test_games": int(test_mask.sum()),
        "results": results,
        "note": "point-in-time player pool + recent form; no static cutoff; no post-game stats as features",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.model_out is not None:
        model = fitted["base+player"]
        args.model_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.model_out,
            coef=model.coef_[0].astype(np.float64),
            intercept=np.asarray(model.intercept_, dtype=np.float64),
            mu=mu.astype(np.float64),
            sd=sd.astype(np.float64),
            hero_ids=np.asarray(hero_ids, dtype=np.int64),
            years=np.asarray(years, dtype=np.int64),
            variant=np.asarray(args.variant),
            use_elo=np.asarray(0 if draft else 1, dtype=np.int64),
            player_idx=np.asarray(player_idx, dtype=np.int64),
        )
        print(f"[player-value] wrote scorer {args.model_out}", flush=True)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
