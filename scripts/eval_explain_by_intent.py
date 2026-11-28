"""Explainable BP: does counterfactual win-rate gain explain model-vs-coach
disagreement, and for which coach intents?

For each 2026-10 pick decision with a weak intent label:
  * X = coach's actual pick, Y = v6 selector's top-1 pick;
  * counterfactual = replace X by Y in the acting side's REAL final lineup;
  * delta = P(win | counterfactual) - P(win | real lineup), D-1 match-segment judge.

delta > 0 means the judge prefers the model's choice over the coach's.
If win-rate explanation were universal, delta would be <= 0 for all intents.
We test whether it only holds for the "strength" intent and fails for
combo / counter / replacement / role-fill intents.

Usage:
    python -I scripts/eval_explain_by_intent.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from bp_decision_aid import LineupAid  # noqa: E402


def iter_decisions(games, table, seed=0):
    """Yield every decision state with (mid, game_no, side, kind, actual, date, picks)."""
    rng = np.random.default_rng(seed)
    for _, series in games.groupby("match_id", sort=False):
        used = {}
        for row in series.sort_values("game_no").itertuples(index=False):
            if len(row.bans_blue) < 5 or len(row.bans_red) < 5:
                break
            bt, rt = str(row.blue_team_id), str(row.red_team_id)
            bs = getattr(row, "series_score_blue_before", 0)
            rs = getattr(row, "series_score_red_before", 0)
            state = DraftState(
                hero_table=table, rules_ban_count=5, fearless=True,
                sequence_template="kpl",
                bo=int(row.bo) if hasattr(row, "bo") else 7,
                game_index=int(row.game_no),
                series_score_blue=0 if pd.isna(bs) else int(bs),
                series_score_red=0 if pd.isna(rs) else int(rs),
                blue_used=set(used.get(bt, set())),
                red_used=set(used.get(rt, set())),
            )
            bans = {"blue": [int(x) for x in row.bans_blue],
                    "red": [int(x) for x in row.bans_red]}
            picks = {"blue": [int(x) for x in row.picks_blue],
                     "red": [int(x) for x in row.picks_red]}
            idx = {"bans_blue": 0, "bans_red": 0, "picks_blue": 0, "picks_red": 0}
            ok = True
            for kind, side in state.sequence:
                key = ("bans_" if kind == "ban" else "picks_") + side
                arr = bans[side] if kind == "ban" else picks[side]
                if idx[key] >= len(arr):
                    ok = False
                    break
                hid = arr[idx[key]]
                idx[key] += 1
                pos = table.hero_ids.index(hid)
                if not state.is_legal(pos):
                    ok = False
                    break
                yield (state.clone(), str(row.match_id), int(row.game_no),
                       side, kind, int(hid), str(row.date)[:10],
                       float(row.blue_win), picks["blue"], picks["red"])
                state.apply(pos)
            if not ok:
                break
            used.setdefault(bt, set()).update(picks["blue"])
            used.setdefault(rt, set()).update(picks["red"])


def main() -> None:
    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5)
                  & (games["date"] >= "2026-10-01")
                  & (games["date"] < "2026-11-01")].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    spec_ids = [int(h) for h in json.loads(
        (MODELS_DIR / "feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(heroes, spec_ids)
    apply_meta_override(table, ROOT / "runs/agent_kpl_v6_rank/hero_meta.npz")
    ppo = DraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_ppo.pt")
    seq = SeqDraftPolicy.load(ROOT / "runs/agent_kpl_v6_rank/policy_seq.pt")
    runtime = SeqBlendRuntime(ppo=ppo, seq=seq, table=table,
                              seq_weights=(0.9, 0.9, 1.0, 0.6), temperature=0.85)
    aid = LineupAid(MODELS_DIR / "lineup_win_model.json",
                    ROOT / "data/processed/91m/hero_daily.parquet",
                    strict=True, min_pick_rate=0.0)

    labels = torch.load(ROOT / "runs/intent_labels.pt", map_location="cpu",
                        weights_only=False)["test"]
    intent_of = {}
    for r in labels:
        if str(r["kind"]) != "pick":
            continue
        key = (str(r["mid"]), int(r["gno"]), "pick", int(r["action_hid"]))
        intent_of[key] = str(r["label"])
    print(f"[data] intent-labelled pick decisions in test={len(intent_of)}", flush=True)

    rows = []
    n_seen = n_label = 0
    for state, mid, gno, side, kind, actual, date, blue_win, pb, pr in iter_decisions(games, table):
        if kind != "pick":
            continue
        n_seen += 1
        key = (mid, gno, "pick", actual)
        label = intent_of.get(key)
        if label is None:
            continue
        n_label += 1
        aid.set_date(date)
        top = runtime.topk(state, k=1)
        if not top:
            continue
        y = int(top[0]["hero_id"])
        my, opp = (pb, pr) if side == "blue" else (pr, pb)
        actual_p = float(aid.win_rate(my, opp))
        delta = 0.0
        valid = True
        if y != actual:
            if y in my or y in opp or len(my) != 5:
                valid = False
            else:
                cf = [y if h == actual else h for h in my]
                delta = float(aid.win_rate(cf, opp)) - actual_p
        actual_win = 1.0 if ((side == "blue" and blue_win == 1.0)
                             or (side == "red" and blue_win == 0.0)) else 0.0
        rows.append({
            "mid": mid, "gno": gno, "side": side, "intent": label,
            "actual": actual, "model_choice": y, "same": y == actual,
            "delta": delta, "valid": valid,
            "actual_p": actual_p, "actual_win": actual_win,
        })
        if n_label % 500 == 0:
            print(f"[run] seen={n_seen} labelled={n_label}", flush=True)

    by = defaultdict(list)
    for r in rows:
        if r["valid"] and not r["same"]:
            by[r["intent"]].append(r)
    summary = {}
    for intent, rs in sorted(by.items()):
        ds = np.array([r["delta"] for r in rs])
        summary[intent] = {
            "n": len(rs),
            "mean_delta_pp": float(ds.mean() * 100),
            "frac_judge_prefers_model": float((ds > 0).mean()),
            "median_delta_pp": float(np.median(ds) * 100),
        }
    all_d = np.array([r["delta"] for rs in by.values() for r in rs])
    result = {
        "config": {"n_pick_decisions": n_seen, "n_labelled": n_label,
                   "n_valid_disagreements": int(len(all_d))},
        "by_intent": summary,
        "overall": {
            "mean_delta_pp": float(all_d.mean() * 100) if len(all_d) else None,
            "frac_judge_prefers_model": float((all_d > 0).mean()) if len(all_d) else None,
        },
        "rows": rows,
    }
    out = REPORTS_DIR / "explain_by_intent.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[data] seen={n_seen} labelled={n_label} disagreements={len(all_d)}")
    print(json.dumps({"config": result["config"], "by_intent": summary,
                      "overall": result["overall"]}, ensure_ascii=False, indent=2))
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
