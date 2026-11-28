"""Evaluate KPL BO7 side-choice policies.

Target: after each game 2+, did the previous loser choose blue?
Baselines:
  * always red (the historical majority)
  * recent-window majority (point-in-time, no future leakage)
  * logistic model with game/team features, trained before 2026-10-01

The test split is 2026-10-01..2026-10-27.
"""

from __future__ import annotations
import os

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT = ROOT / "reports/side_choice.json"


def main() -> None:
    series = defaultdict(list)
    with RAW.open(encoding="utf-8") as fh:
        for line in fh:
            g = json.loads(line)
            if str(g.get("date", "")) < "2024-10-01":
                continue
            series[str(g["match_id"])].append(g)
    rows = []
    teams = set()
    for gs in series.values():
        gs = sorted(gs, key=lambda x: int(x.get("game_no", 0)))
        for prev, cur in zip(gs, gs[1:]):
            y = prev.get("y")
            fp = cur.get("first_pick_team1")
            if y is None or fp is None:
                continue
            t1, t2 = str(prev["team1_id"]), str(prev["team2_id"])
            winner = t1 if int(y) == 1 else t2
            loser = t2 if int(y) == 1 else t1
            blue = str(cur["team1_id"]) if fp else str(cur["team2_id"])
            if blue not in (t1, t2):
                continue
            prev_blue = str(prev["team1_id"]) if prev.get("first_pick_team1") else str(prev["team2_id"])
            rows.append(
                {
                    "date": str(cur.get("date", ""))[:10],
                    "game": int(cur.get("game_no", 0)),
                    "loser_team": loser,
                    "winner_team": winner,
                    "loser_was_blue": int(prev_blue == loser),
                    "blue_is_loser": int(blue == loser),
                }
            )
            teams.update((loser, winner))
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    train = df[df["date"] < "2026-10-01"].copy()
    test = df[df["date"] >= "2026-10-01"].copy()

    def onehot(d: pd.DataFrame) -> pd.DataFrame:
        cols = {"game": d["game"].to_numpy(), "loser_was_blue": d["loser_was_blue"].to_numpy()}
        for t in sorted(teams):
            cols[f"loser_{t}"] = (d["loser_team"] == t).astype(int).to_numpy()
            cols[f"winner_{t}"] = (d["winner_team"] == t).astype(int).to_numpy()
        return pd.DataFrame(cols)

    x_tr, x_te = onehot(train), onehot(test)
    scaler = StandardScaler().fit(x_tr)
    model = LogisticRegression(max_iter=3000, class_weight="balanced", C=0.2)
    model.fit(scaler.transform(x_tr), train["blue_is_loser"])

    def metric(y, p, pred):
        return {
            "n": int(len(y)),
            "accuracy": float(accuracy_score(y, pred)),
            "log_loss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "positive_rate": float(np.mean(y)),
        }

    # recent-window majority, updated only with past transitions
    recent = []
    recent_pred = []
    for row in df.itertuples(index=False):
        if row.date >= pd.Timestamp("2026-10-01") and recent:
            recent_pred.append(int(np.mean(recent[-100:]) >= 0.5))
        if row.date >= pd.Timestamp("2026-10-01"):
            recent.append(row.blue_is_loser)
    test_recent = test.iloc[: len(recent_pred)].copy()
    recent_prob = np.full(len(test_recent), np.mean(recent_pred), dtype=float)

    # always red / always blue
    always_red = np.zeros(len(test), dtype=int)
    always_blue = np.ones(len(test), dtype=int)
    p_red = np.zeros(len(test), dtype=float)
    p_blue = np.ones(len(test), dtype=float)

    p_model = model.predict_proba(scaler.transform(x_te))[:, 1]
    pred_model = (p_model >= 0.5).astype(int)

    result = {
        "transitions": int(len(df)),
        "train": int(len(train)),
        "test": int(len(test)),
        "train_blue_rate": float(train["blue_is_loser"].mean()),
        "test_blue_rate": float(test["blue_is_loser"].mean()),
        "always_red": metric(test["blue_is_loser"], p_red, always_red),
        "always_blue": metric(test["blue_is_loser"], p_blue, always_blue),
        "logistic": metric(test["blue_is_loser"], p_model, pred_model),
        "recent_100": metric(
            test_recent["blue_is_loser"].to_numpy(),
            np.clip(recent_prob, 1e-4, 1 - 1e-4),
            np.asarray(recent_pred),
        ),
        "coefficients": {
            "game": float(model.coef_[0][0]),
            "loser_was_blue": float(model.coef_[0][1]),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[side] wrote {OUT}")


if __name__ == "__main__":
    main()
