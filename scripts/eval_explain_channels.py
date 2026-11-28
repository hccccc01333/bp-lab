"""Two-channel explanation study: win-rate vs relational signals.

Same 1,650 intent-labelled 2026-10 pick decisions as eval_explain_by_intent.py.
For each decision, X = coach pick, Y = v6 top-1 pick.  We ask which channel
"explains" the coach, i.e. scores X above Y:

  win      - D-1 match-segment shrunk win-rate gain of the hero
  duo      - official synergy index with our current picks
  counter  - official counter index against opponent current picks
  binding  - max lift of a validated strong-binding pair with our picks
  rel      - standardized combination of duo/counter/binding

Hypothesis: the win channel explains P1/P6, while relational channels explain
P2 (combo) / P3 (counter) / P4 (replacement), filling the gap found in
docs/explain_by_intent.md.

CAVEAT: relation tables are a current snapshot (2026-11-07), not point-in-time;
this is a development test, not a clean temporal holdout.

Usage:
    python -I scripts/eval_explain_channels.py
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

from kplbp.env.draft import HeroTable, apply_meta_override  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, MODELS_DIR, REPORTS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
from kplbp.rl.seq_runtime import SeqBlendRuntime  # noqa: E402
from bp_decision_aid import LineupAid  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402
from eval_explain_by_intent import iter_decisions  # noqa: E402
from kplbp.rl.selector_runtime import load_capability_table, load_role_table  # noqa: E402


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

    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, _ = load_relation_matrices(
        ROOT / "data/processed/camp_hero_relations_ui.jsonl",
        list(table.hero_ids), name_to_id)
    pos = {int(h): i for i, h in enumerate(table.hero_ids)}
    binding = json.loads((REPORTS_DIR / "binding_belief.json").read_text(encoding="utf-8"))["pairs"]
    pairs = []
    for p in binding:
        a, b = name_to_id.get(str(p["a"])), name_to_id.get(str(p["b"]))
        if a in pos and b in pos:
            pairs.append((pos[a], pos[b], float(p["lift"])))
    caps = load_capability_table(ROOT / "data/kb/hero_capabilities_133.csv")
    roles = load_role_table(ROOT / "data/kb/hero_roles_133.csv")
    capvec = {int(table.hero_ids[p]): np.asarray(
        [caps.get(int(table.hero_ids[p]), {}).get(k, 0.0) for k in (
            "前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")],
        dtype=float) for p in range(len(table.hero_ids))}
    print(f"[data] relation matrices {counter.shape}, binding pairs={len(pairs)}, caps={len(capvec)}", flush=True)

    labels = torch.load(ROOT / "runs/intent_labels.pt", map_location="cpu",
                        weights_only=False)["test"]
    intent_of = {}
    for r in labels:
        if str(r["kind"]) == "pick":
            intent_of[(str(r["mid"]), int(r["gno"]), "pick", int(r["action_hid"]))] = str(r["label"])

    CHANNELS = ("win", "duo", "counter", "binding", "rel", "capsim")

    def channel_scores(h, own_pos, opp_pos, date, banned_hid=None):
        a = {}
        aid.set_date(date)
        hid = int(table.hero_ids[h])
        a["win"] = aid.gain(hid) or 0.0
        a["duo"] = float(duo[h, own_pos].mean()) if own_pos else 0.0
        a["counter"] = float(counter[h, opp_pos].mean()) if opp_pos else 0.0
        a["binding"] = max([lift for x, y, lift in pairs
                            if (x == h and y in own_pos) or (y == h and x in own_pos)]
                           or [0.0])
        a["rel"] = a["duo"] + a["counter"] + a["binding"]
        # replacement channel: role + capability similarity to the strongest
        # hero the opponent banned (the P4 weak-label definition).
        a["capsim"] = 0.0
        if banned_hid is not None and banned_hid in pos:
            bh = int(banned_hid)
            role_match = float(roles.get(hid, "") == roles.get(bh, "")
                               and roles.get(hid, "") != "")
            ca, cb = capvec.get(hid), capvec.get(bh)
            sim = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8)) \
                if ca is not None and cb is not None and ca.any() and cb.any() else 0.0
            a["capsim"] = 0.6 * role_match + 0.4 * sim
        return a

    rows = []
    for state, mid, gno, side, kind, actual, date, blue_win, pb, pr in iter_decisions(games, table):
        if kind != "pick":
            continue
        label = intent_of.get((mid, gno, "pick", actual))
        if label is None:
            continue
        x = pos.get(actual)
        if x is None:
            continue
        top = runtime.topk(state, k=1)
        if not top:
            continue
        y = pos.get(int(top[0]["hero_id"]))
        if y is None:
            continue
        opp_side = "red" if side == "blue" else "blue"
        own_pos = [pos[int(h)] for h in state.picks(side) if int(h) in pos]
        opp_pos = [pos[int(h)] for h in state.picks(opp_side) if int(h) in pos]
        opp_bans = [int(h) for h in state.bans(opp_side) if int(h) in pos]
        banned_hid = (max(opp_bans, key=lambda h: float(table.meta_pick_rate[pos[h]]))
                      if opp_bans else None)
        sx = channel_scores(x, own_pos, opp_pos, date, banned_hid)
        sy = channel_scores(y, own_pos, opp_pos, date, banned_hid)
        # percentile of coach pick among all legal heroes, per channel
        legal = [i for i in np.flatnonzero(state.legal_mask()) if i in pos]
        pool = [sx] + [channel_scores(h, own_pos, opp_pos, date, banned_hid)
                       for h in legal if h != x]
        pct = {c: float(np.mean([pool[j][c] < sx[c] for j in range(len(pool))]))
               for c in CHANNELS}
        rows.append({
            "mid": mid, "intent": label, "same": x == y,
            "beats": {c: sx[c] > sy[c] for c in CHANNELS},
            "pct": pct,
        })

    by = defaultdict(list)
    for r in rows:
        if not r["same"]:
            by[r["intent"]].append(r)
    summary = {}
    for intent, rs in sorted(by.items()):
        summary[intent] = {
            "n": len(rs),
            **{f"{c}_coach_above_model": float(np.mean([r["beats"][c] for r in rs]))
               for c in CHANNELS},
            **{f"{c}_coach_pct": float(np.mean([r["pct"][c] for r in rs]))
               for c in CHANNELS},
        }
    result = {
        "config": {"n_labelled": len(rows),
                   "n_disagreements": sum(len(v) for v in by.values()),
                   "channels": list(CHANNELS)},
        "by_intent": summary,
        "rows": rows,
    }
    out = REPORTS_DIR / "explain_channels.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[data] labelled={len(rows)} disagreements={result['config']['n_disagreements']}")
    for intent, s in summary.items():
        print(f"{intent:14s} n={s['n']:4d} " + " ".join(
            f"{c}={s[c+'_coach_above_model']:.3f}" for c in CHANNELS))
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
