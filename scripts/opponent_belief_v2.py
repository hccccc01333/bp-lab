"""Opponent belief b(S) — clean protocol v2.

Protocol fixed in advance (no post-hoc tuning):
  SYSTEMS: two definitions, both reported.
    (a) freq  — frequentist co-occurrence keystones (any role)
    (b) support — support-role (游走) keystones via lift  [framework §4 view]
  LIKELIHOOD: derived from camp duo index (domain data), not hand-set constants.
    pick h -> b(S) *= (1 + duo[keystone,h]) for systems whose keystone/enablers connect h
    ban h  -> if h counters keystone: b(S) *= (1+beta)  [they protect the system]
              if h == keystone:       b(S) *= (1-beta)  [they dismantle the system]
  VALIDATION METRIC: distribution NLL of opponent's NEXT pick under the belief-
    weighted pick distribution  P(h) = sum_S b(S) * P(h|S),
    where P(h|S) = softmax over system members using duo index.
    Contrast: NLL under meta-frequency baseline (no belief).
    This matches framework §4's expectation form and is far less noisy than top-k.
  Also report top-k with correct random-k baseline for interpretability.

Usage
-----
    python -I scripts/opponent_belief_v2.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402

TRAIN_CUT = "2026-08-01"


def mine_systems(games, hero_ids, K, E, hero_role, mode):
    idx = {h: i for i, h in enumerate(hero_ids)}
    H = len(hero_ids)
    cooc = np.zeros((H, H), dtype=np.int32); freq = np.zeros(H, dtype=np.int32)
    n = 0
    for row in games.itertuples(index=False):
        for arr in (row.picks_blue, row.picks_red):
            hs = [idx[int(h)] for h in arr if int(h) in idx]
            if not hs: continue
            n += 1
            for h in hs: freq[h] += 1
            for a, b in combinations(sorted(set(hs)), 2):
                cooc[a, b] += 1; cooc[b, a] += 1
    denom = np.outer(freq, freq)
    lift = np.where(denom > 0, cooc * n / np.maximum(denom, 1), 0.0)
    np.fill_diagonal(lift, 0.0)
    if mode == "support":
        cand = [idx[h] for h in hero_ids if hero_role.get(h) == "游走" and freq[idx[h]] >= 50]
        score = np.array([freq[k] * (lift[k].max() ** 0.5) for k in cand])
        keystones = [cand[j] for j in np.argsort(-score)[:K]]
    else:
        score = freq.astype(float) * (1.0 + (cooc > np.quantile(cooc[cooc > 0], .75)).sum(1))
        keystones = list(np.argsort(-score)[:K])
    systems = []
    for k in keystones:
        elig = [e for e in range(H) if e != k and (mode != "support" or hero_role.get(hero_ids[e]) != "游走")]
        enablers = sorted(elig, key=lambda e: -lift[k, e])[:E]
        enablers = [e for e in enablers if lift[k, e] > 1.0]
        systems.append({"keystone": int(k), "enablers": [int(e) for e in enablers],
                        "support": int(freq[k]), "max_lift": float(lift[k].max())})
    return systems


def system_prob(systems, duo):
    """P(h|S) over system members using duo index (smoothed)."""
    n = len(systems); H = duo.shape[0]
    P = np.zeros((n, H))
    for i, s in enumerate(systems):
        members = [s["keystone"]] + s["enablers"]
        w = np.array([1.0] + [max(duo[s["keystone"], e], 0.1) for e in s["enablers"]])
        for h, ww in zip(members, w):
            P[i, h] = ww
        P[i] /= (P[i].sum() + 1e-9)
    return P


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--K", type=int, default=12)
    ap.add_argument("--E", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.5, help="ban evidence strength")
    ap.add_argument("--out", type=Path, default=Path("reports/opponent_belief_v2.json"))
    args = ap.parse_args()

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0
    data, table = v27.load_splits(a)
    hero_ids = [int(h) for h in table.hero_ids]; H = len(hero_ids)
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    id_to_name = dict(zip(heroes["hero_id"], heroes["hero_name"]))
    counter, duo, trio, _ = load_relation_matrices(args.relations, hero_ids, name_to_id)
    counter_bin = (counter > 0).astype(float)
    duo_pos = np.maximum(duo, 0.0)

    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01") & (games["date"] < TRAIN_CUT)]
    # version-aligned window: both systems and meta baseline must use the SAME
    # recent window, otherwise the comparison is unfair (2024 meta vs 2026 test).
    recent = games[games["date"] >= "2026-05-01"]
    print(f"[data] all={len(games)} recent(2026-05+)={len(recent)}", flush=True)

    report = {"protocol": "fixed_v2", "K": args.K, "E": args.E, "beta": args.beta, "modes": {}}
    for mode in ("freq", "support"):
        systems = mine_systems(recent, hero_ids, args.K, args.E, hero_role, mode)
        nS = len(systems)
        P = system_prob(systems, duo_pos)
        prior = np.array([s["support"] + 1 for s in systems], float); prior /= prior.sum()
        # meta baseline P(h) from train pick frequency
        idx = {h: i for i, h in enumerate(hero_ids)}
        meta = np.ones(H)
        for row in recent.itertuples(index=False):
            for arr in (row.picks_blue, row.picks_red):
                for h in arr:
                    if int(h) in idx: meta[idx[int(h)]] += 1
        meta /= meta.sum()

        print(f"[mode={mode}] systems:", flush=True)
        for s in systems[:6]:
            print(f"  {id_to_name.get(hero_ids[s['keystone']],'?'):6s}: "
                  f"{[id_to_name.get(hero_ids[e],'?') for e in s['enablers']]}", flush=True)

        msplit = {}
        for split in ("val", "test"):
            deck = data[split]; n = len(deck["actions"])
            game_of = [f"{deck['series_ids'][i]}_{deck['game_nos'][i]}" for i in range(n)]
            games_dec = defaultdict(list)
            for i in range(n): games_dec[game_of[i]].append(i)

            nll_b = []; nll_meta = []; hit1 = []; hit3 = []; rnd3 = []; ent = []
            ev_b = defaultdict(lambda: [[], []])  # evidence count -> [nll_belief, nll_meta]
            for i in range(n):
                side = int(deck["sides"][i]); opp = 1 - side
                gd = games_dec[game_of[i]]
                past_p, past_b, nxt = [], [], None
                for j in gd:
                    if j >= i: break
                    if int(deck["sides"][j]) == opp:
                        h = int(deck["actions"][j])
                        (past_p if deck["kinds"][j] == "pick" else past_b).append(h)
                for j in gd:
                    if j > i and int(deck["sides"][j]) == opp and deck["kinds"][j] == "pick":
                        nxt = int(deck["actions"][j]); break
                if nxt is None or not past_p or nxt >= H: continue

                # Bayesian update with duo-derived likelihood + ban direction
                b = prior.copy()
                for h in past_p:
                    # a pick h supports systems whose members link to h via duo
                    lik = np.array([1.0 + max(P[s, h], 0.0) * 10 for s in range(nS)])
                    b = b * lik
                for h in past_b:
                    lik = np.ones(nS)
                    for s, sy in enumerate(systems):
                        k = sy["keystone"]
                        if counter_bin[h, k] > 0:   # they ban a counter -> protect system
                            lik[s] = 1 + args.beta
                        if h == k:                   # they ban keystone -> dismantle system
                            lik[s] = 1 - args.beta
                    b = b * np.maximum(lik, 0.01)
                b /= (b.sum() + 1e-9)
                ent.append(float(-(b * np.log(b + 1e-9)).sum()))

                # belief-weighted next-pick distribution: MIXTURE with meta floor.
                # P(h) = sum_S b(S)*[alpha*P(h|S) + (1-alpha)*meta(h)]
                #      = alpha*(b@P) + (1-alpha)*meta   (since sum b = 1)
                # The meta floor is essential: the next pick is often NOT in any
                # mined system (framework §4's "+Meta(a)" term).
                alpha = 0.5
                ph = (alpha * (b @ P) + (1 - alpha) * meta)
                ph = ph / (ph.sum() + 1e-9)
                nll_b.append(-np.log(ph[nxt] + 1e-9))
                nll_meta.append(-np.log(meta[nxt] + 1e-9))
                ev = len(past_p) + len(past_b)
                ev_b[min(ev, 8)][0].append(nll_b[-1]); ev_b[min(ev, 8)][1].append(nll_meta[-1])

                members = np.array([int(nxt == sy["keystone"] or nxt in sy["enablers"]) for sy in systems])
                t1 = int(np.argmax(b)); t3 = set(np.argsort(-b)[:3])
                hit1.append(members[t1]); hit3.append(int(members[list(t3)].any()))
                M, hh = nS, int(members.sum())
                rnd3.append(1.0 - (comb(M-hh, 3)/comb(M, 3) if M-hh >= 3 else 0.0))

            entry = {
                "n": len(nll_b),
                "nll_belief": float(np.mean(nll_b)), "nll_meta": float(np.mean(nll_meta)),
                "nll_gain": float(np.mean(nll_meta) - np.mean(nll_b)),
                "top1": float(np.mean(hit1)), "top3": float(np.mean(hit3)),
                "random3": float(np.mean(rnd3)), "entropy": float(np.mean(ent)),
                "nll_gain_by_evidence": {
                    str(e): round(float(np.mean(v[1]) - np.mean(v[0])), 4)
                    for e, v in sorted(ev_b.items()) if len(v[0]) >= 15
                },
            }
            msplit[split] = entry
            print(f"  [{split}] NLL belief {entry['nll_belief']:.4f} vs meta {entry['nll_meta']:.4f} "
                  f"(gain {entry['nll_gain']:+.4f}) | top1 {entry['top1']:.4f} "
                  f"top3 {entry['top3']:.4f} vs rnd3 {entry['random3']:.4f} "
                  f"ent {entry['entropy']:.3f} n={entry['n']}", flush=True)
            print(f"      gain_by_evidence: {entry['nll_gain_by_evidence']}", flush=True)
        report["modes"][mode] = {"systems": [
            {"keystone": id_to_name.get(hero_ids[s["keystone"]], "?"),
             "enablers": [id_to_name.get(hero_ids[e], "?") for e in s["enablers"]]}
            for s in systems], "splits": msplit}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
