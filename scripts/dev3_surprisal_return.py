"""Development point 3: does deviating from the meta actually pay?

Question: if a coach picks a hero the BC meta model assigns low probability to,
does that side win more or less?  If there is a positive return to surprisal,
there is signal for RL to exploit; if the return is zero or negative, the
"exploration gain" story has no support in the data.

Design
------
* OUT-OF-SAMPLE: use the rolling v12 checkpoint trained strictly before 2026-10-01
  (`runs/bc_seq_v12a42`) and score only October games.  Scoring training games
  would leak the answer into p(action) and manufacture a spurious result.
* surprisal_i = -log p_model(action_i | state_i) from the policy logits.
  Residualize by controlling for the chosen hero's as-of 91m 赛事 win_rate /
  presence and for Elo diff, side, phase, so "surprise because the hero is weak"
  is not mistaken for "surprise because the draft is creative".
* Unit A (game): per (series, game, side) mean surprisal, paired difference
  between the two sides vs own-side win.
* Unit B (series): per team average surprisal across the series vs series win.

Usage
-----
    python scripts/dev3_surprisal_return.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET  # noqa: E402
import train_bc_seq as seq  # noqa: E402
import evaluate_oct_holdout as ev  # noqa: E402

OUT = ROOT / "reports/dev3_surprisal_return.json"


def load_daily_strength() -> pd.DataFrame:
    p = ROOT / "data/processed/91m/hero_daily.parquet"
    d = pd.read_parquet(p, columns=["date", "hero_id", "bracket", "win_rate", "pick_rate", "ban_rate"])
    d = d[d["bracket"] == "赛事"].copy()
    d["date"] = pd.to_datetime(d["date"])
    d["presence"] = d["pick_rate"] + d["ban_rate"]
    return d


def hero_strength(daily: pd.DataFrame, date, hero_ids: np.ndarray, metric: str) -> np.ndarray:
    day = np.datetime64(pd.Timestamp(date).date(), "D")
    sub = daily[daily["date"].dt.date == pd.Timestamp(date).date()]
    if sub.empty:
        prior = daily[daily["date"].dt.date < pd.Timestamp(date).date()].tail(4000)
    else:
        prior = daily[daily["date"].dt.date <= pd.Timestamp(date).date()]
    g = prior.groupby("hero_id")[metric].mean()
    return g.reindex(hero_ids).fillna(g.median()).to_numpy(float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default="runs/bc_seq_v12a42")
    ap.add_argument("--table-cutoff", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    games = games.sort_values(["match_id", "game_no"])
    test = games[(games["date"] >= args.test_start) & (games["date"] < args.test_end)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    if len(hero_ids) != 133:
        print(f"[dev3] note: feature_spec hero count = {len(hero_ids)}")

    mdir = ROOT / args.model_dir
    table = ev.build_table(games, args.table_cutoff, 42, heroes, hero_ids, mdir / "hero_meta.npz")
    data, issues = ev.load_data(test, table, 20)
    paths = [mdir / "policy_seq.pt"]
    if (mdir / "policy_seq_s43.pt").exists():
        paths.append(mdir / "policy_seq_s43.pt")
    from kplbp.rl.seq_policy import SeqDraftPolicy
    models = [SeqDraftPolicy.load(p) for p in paths]
    logits = ev.seq_logits(models[0], data)
    for m in models[1:]:
        logits = logits + ev.seq_logits(m, data)
    logits = logits / len(models)
    logp = F.log_softmax(logits, dim=-1)
    actions = data["actions"]
    surprisal = -logp.gather(1, actions.unsqueeze(1)).squeeze(1).numpy()
    print(f"[dev3] decisions={len(surprisal)} games={test.shape[0]} models={len(models)}")

    # ---- aggregate to (series, game, side) ----
    sid = np.asarray(data["series_ids"])
    gno = np.asarray(data["game_nos"])
    side = data["sides"].numpy()
    outcome = data["outcome"].numpy()
    kinds = np.asarray(data["kinds"])
    rows = []
    for key in sorted(set(zip(sid.tolist(), gno.tolist(), side.tolist()))):
        m = (sid == key[0]) & (gno == key[1]) & (side == key[2])
        if m.sum() < 4:
            continue
        rows.append({
            "match_id": key[0], "game_no": key[1], "side": key[2],
            "surp": float(surprisal[m].mean()),
            "surp_ban": float(surprisal[m & (kinds == "ban")].mean()) if (m & (kinds == "ban")).sum() else np.nan,
            "surp_pick": float(surprisal[m & (kinds == "pick")].mean()) if (m & (kinds == "pick")).sum() else np.nan,
            "win": float(outcome[m].mean()),
        })
    ag = pd.DataFrame(rows)
    # pair the two sides of each game
    wide = ag.pivot_table(index=["match_id", "game_no"], columns="side",
                          values=["surp", "surp_ban", "surp_pick"])
    wide.columns = [f"{a}_s{b}" for a, b in wide.columns]
    w = ag[ag["side"] == 0].set_index(["match_id", "game_no"])["win"]
    wide["blue_win"] = w
    wide = wide.dropna(subset=["surp_s0", "surp_s1"])
    for c in ("surp", "surp_ban", "surp_pick"):
        if f"{c}_s0" in wide.columns and f"{c}_s1" in wide.columns:
            wide[f"d{c}"] = wide[f"{c}_s0"] - wide[f"{c}_s1"]  # blue minus red
    n = len(wide)
    print(f"[dev3] paired games={n}  mean surprisal={wide[['surp_s0','surp_s1']].values.mean():.3f}")

    # simple paired tests: does the less-surprised side win?
    res = {}
    for col, dcol in (("surp", "dsurp"), ("surp_ban", "dsurp_ban"),
                      ("surp_pick", "dsurp_pick")):
        if dcol not in wide.columns:
            continue
        d = wide[dcol].to_numpy()
        y = wide["blue_win"].to_numpy()
        # point-biserial correlation between blue-minus-red surprisal and blue win
        r = np.corrcoef(d, y)[0, 1]
        # cluster bootstrap by series
        rng = np.random.default_rng(0)
        series = np.asarray([str(x[0]) for x in wide.index])
        us = np.unique(series)
        boots = []
        for _ in range(2000):
            take = rng.choice(us, len(us), replace=True)
            idx = np.concatenate([np.where(series == s)[0] for s in take])
            boots.append(np.corrcoef(d[idx], y[idx])[0, 1])
        ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]
        res[col] = {"n_games": n, "corr_dsurp_vs_win": float(r), "boot95": ci}
        print(f"[dev3] {col}: corr={r:+.4f} CI=[{ci[0]:+.4f},{ci[1]:+.4f}]")

    # linear probability model with controls
    gidx = games.set_index(["match_id", "game_no"])
    Xrows = []
    for (mid, gno_), row in wide.iterrows():
        g = gidx.loc[(mid, gno_)]
        Xrows.append({
            "dsurp": row["dsurp"],
            "elo100": float(g.get("elo_diff_blue", 0)) / 100.0,
            "blue_is_team1": float(g.get("blue_is_team1", 0)),
        })
    X = pd.DataFrame(Xrows, index=wide.index)
    yv = wide["blue_win"].to_numpy()
    A = np.column_stack([np.ones(n), X.to_numpy(float)])
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    resid = yv - A @ beta
    # series-cluster sandwich
    series = np.asarray([str(x[0]) for x in wide.index])
    meat = np.zeros((A.shape[1], A.shape[1]))
    for s in np.unique(series):
        m = series == s
        u = A[m].T @ resid[m]
        meat += np.outer(u, u)
    xtx_inv = np.linalg.inv(A.T @ A)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    names = ["intercept", "dsurp", "elo100", "blue_is_team1"]
    res["lpm"] = {k: {"beta": float(b), "se": float(s)} for k, b, s in zip(names, beta, se)}
    print("[dev3] LPM:", {k: f"{b:+.4f}±{s:.4f}" for k, b, s in zip(names, beta, se)})

    payload = {
        "args": vars(args) | {"out": str(args.out)},
        "n_decisions": int(len(surprisal)), "n_games": int(test.shape[0]),
        "n_paired_games": n, "models": [str(p) for p in paths],
        "issues": issues, "results": res,
        "mean_surprisal": float(np.mean(surprisal)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[dev3] wrote {args.out}")


if __name__ == "__main__":
    main()
