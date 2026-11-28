"""Opponent-belief b(S): mine systems from KPL history, then validate the belief.

This is the framework's §4 belief layer, implemented as a real latent-state
model rather than flat prefix features.

STEP 1 — define a computable system space S:
    Mine frequent hero co-occurrence patterns from 5-ban KPL drafts (2024-10+).
    A "system" = a keystone hero + its enablers, where enablers are the heroes
    most frequently drafted together with the keystone (lift over base rate).
    Keep the top-K systems by support.  Derive from TRAIN only (as-of).

STEP 2 — Bayesian sequential update b_t(S):
    Prior = keystone meta pick rate.
    Each opponent action updates b:
        opponent picks hero h  -> likelihood high for systems whose keystone/enablers include h
        opponent BANS hero h   -> likelihood high for systems where h is a counter to the keystone
    b normalized after each hand.  This is a genuine posterior over latent systems.

STEP 3 — validate the belief ITSELF (the key test, not outcome AUC):
    At hand t, does b_t(S) predict the opponent's hand t+1 action?
        - next-opponent-pick: is it in the top-1 / top-3 system predicted by b_t?
        - baseline 1: uniform over systems
        - baseline 2: most-recent opponent pick's own system (recency heuristic)
    If b_t predicts opponent actions above baseline, the belief is real.

STEP 4 (only if step 3 passes) — feed b(S) into the selector.

Usage
-----
    python -I scripts/opponent_belief.py
    python -I scripts/opponent_belief.py --val-only   # step 1-3 only
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402

SYSTEM_K = 12          # number of systems to mine
ENABLER_N = 3          # enablers per system (with keystone = 4-hero system)
TRAIN_CUT = "2026-08-01"


def mine_systems(games: pd.DataFrame, hero_ids: list[int], K: int, E: int, hero_role: dict):
    """Mine keystone+enabler systems from co-occurrence in TRAIN drafts.

    Key domain insight: a system's keystone is a SUPPORT (游走位) hero — 大乔,
    鲁班大师, 盾山, 孙膑 — that enables carries, NOT the high-frequency carries
    themselves.  Enablers are chosen by LIFT over baseline co-occurrence to
    avoid the "both just popular" false correlation.
    """
    idx = {h: i for i, h in enumerate(hero_ids)}
    H = len(hero_ids)
    cooc = np.zeros((H, H), dtype=np.int32)
    freq = np.zeros(H, dtype=np.int32)
    n_drafts = 0
    for row in games.itertuples(index=False):
        for arr in (row.picks_blue, row.picks_red):
            hs = [idx[int(h)] for h in arr if int(h) in idx]
            if not hs:
                continue
            n_drafts += 1
            for h in hs:
                freq[h] += 1
            for a, b in combinations(sorted(set(hs)), 2):
                cooc[a, b] += 1; cooc[b, a] += 1
    # LIFT(k,e) = P(k,e) / (P(k)P(e)) = cooc * n_drafts / (freq_k * freq_e)
    denom = np.outer(freq, freq)
    lift = np.where(denom > 0, cooc * n_drafts / np.maximum(denom, 1), 0.0)
    np.fill_diagonal(lift, 0.0)

    # keystone candidates: support heroes only (role == 游走), with enough support
    cand = [idx[h] for h in hero_ids if hero_role.get(h) == "游走" and freq[idx[h]] >= 50]
    if not cand:  # fallback if role data missing
        cand = list(range(H))
    # score support heroes by (pick freq) * (max lift they enable)
    score = np.array([freq[k] * (lift[k].max() ** 0.5) for k in cand])
    keystones = [cand[j] for j in np.argsort(-score)[:K]]

    systems = []
    for k in keystones:
        # enablers = highest-lift partners, excluding supports themselves
        elig = [e for e in range(H) if e != k and hero_role.get(hero_ids[e]) != "游走"]
        enablers = sorted(elig, key=lambda e: -lift[k, e])[:E]
        enablers = [e for e in enablers if lift[k, e] > 1.0]
        systems.append({"keystone": int(k), "enablers": [int(e) for e in enablers],
                        "support": int(freq[k]), "score": float(score[cand.index(k)]),
                        "max_lift": float(lift[k].max())})
    return systems, lift, freq


def build_likelihood(systems, counter, H):
    """For each system, prepare likelihood lookup over opponent actions.

    pick likelihood: hero is keystone (strong) or enabler (medium) or countered-by... 
    ban likelihood:  hero counters the keystone (they are removing our counter-threat,
                     i.e. protecting that system) -> medium evidence.
    """
    n = len(systems)
    pick_ll = np.ones((n, H), dtype=float)
    ban_ll = np.ones((n, H), dtype=float)
    for i, s in enumerate(systems):
        k = s["keystone"]
        pick_ll[i, k] = 6.0
        for e in s["enablers"]:
            pick_ll[i, e] = 3.0
        # ban evidence: h counters keystone -> they fear that counter -> system likely
        counters_of_k = np.where(counter[:, k] > 0)[0]
        ban_ll[i, counters_of_k] = 2.0
        ban_ll[i, k] = 1.5
    return pick_ll, ban_ll


def belief_update(picks, bans, prior, pick_ll, ban_ll):
    """Bayesian posterior over systems given opponent's observed picks and bans."""
    b = prior.copy()
    for h in picks:
        b = b * pick_ll[:, h]
    for h in bans:
        b = b * ban_ll[:, h]
    s = b.sum()
    return b / s if s > 0 else prior.copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--val-only", action="store_true")
    ap.add_argument("--K", type=int, default=SYSTEM_K)
    ap.add_argument("--E", type=int, default=ENABLER_N)
    ap.add_argument("--out", type=Path, default=Path("reports/opponent_belief.json"))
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
    hero_ids = [int(h) for h in table.hero_ids]
    H = len(hero_ids)

    # counter matrix in table-index space
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    from evaluate_camp_relation_prior import load_relation_matrices
    counter, duo, trio, _ = load_relation_matrices(args.relations, hero_ids, name_to_id)
    counter_bin = (counter > 0).astype(float)

    # STEP 1: mine systems from TRAIN-era games only
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01") & (games["date"] < TRAIN_CUT)]
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    systems, lift, freq = mine_systems(games, hero_ids, args.K, args.E, hero_role)
    print(f"[systems] mined {len(systems)} from {len(games)} train games", flush=True)
    id_to_name = dict(zip(heroes["hero_id"], heroes["hero_name"]))
    for s in systems[:12]:
        ks = id_to_name.get(hero_ids[s["keystone"]], "?")
        es = [id_to_name.get(hero_ids[e], "?") for e in s["enablers"]]
        print(f"  K={ks:6s} enablers={es} support={s['support']} lift={s['max_lift']:.2f}", flush=True)

    prior = np.array([freq[s["keystone"]] + 1 for s in systems], dtype=float)
    prior /= prior.sum()
    pick_ll, ban_ll = build_likelihood(systems, counter_bin, H)

    # STEP 2-3: validate belief on val and test
    report = {"K": args.K, "E": args.E, "n_train_games": len(games),
              "systems": [{"keystone": id_to_name.get(hero_ids[s["keystone"]], "?"),
                           "enablers": [id_to_name.get(hero_ids[e], "?") for e in s["enablers"]],
                           "support": s["support"], "max_lift": round(s["max_lift"], 2)} for s in systems],
              "splits": {}}
    splits = ["val", "test"] if not args.val_only else ["val"]
    for split in splits:
        deck = data[split]
        n = len(deck["actions"])
        # group decisions by game for "next opponent action" lookup
        game_of = [f"{deck['series_ids'][i]}_{deck['game_nos'][i]}" for i in range(n)]
        games_dec = defaultdict(list)
        for i in range(n):
            games_dec[game_of[i]].append(i)

        stats = defaultdict(lambda: [0, 0])  # name -> [hits, total]
        entropy_by_step = defaultdict(list)
        for i in range(n):
            side = int(deck["sides"][i]); opp = 1 - side
            gdec = games_dec[game_of[i]]
            # opponent's past picks/bans before hand i, and NEXT pick after hand i
            past_picks, past_bans, next_pick = [], [], None
            for j in gdec:
                if j >= i:
                    break
                if int(deck["sides"][j]) == opp:
                    h = int(deck["actions"][j])
                    if deck["kinds"][j] == "pick":
                        past_picks.append(h)
                    else:
                        past_bans.append(h)
            for j in gdec:
                if j <= i:
                    continue
                if int(deck["sides"][j]) == opp and deck["kinds"][j] == "pick":
                    next_pick = int(deck["actions"][j]); break
            if next_pick is None or not past_picks:
                continue
            b = belief_update(past_picks, past_bans, prior, pick_ll, ban_ll)
            ent = float(-(b * np.log(b + 1e-9)).sum())
            entropy_by_step[len(past_picks)].append(ent)

            # system membership of the next pick
            membership = np.array([int(next_pick == s["keystone"] or next_pick in s["enablers"])
                                   for s in systems])
            top1 = int(np.argmax(b)); top3 = set(np.argsort(-b)[:3])
            stats["belief_top1"][0] += membership[top1]; stats["belief_top1"][1] += 1
            stats["belief_top3"][0] += int(membership[list(top3)].any()); stats["belief_top3"][1] += 1
            # mass-based: sum of b over systems that contain the next pick
            stats["belief_mass"][0] += float(b[membership.astype(bool)].sum()); stats["belief_mass"][1] += 1
            # population baseline: how often does a RANDOM system contain the pick?
            pop = float(membership.mean())
            # random-top3 baseline: probability at least one of 3 random systems hits
            # = 1 - C(M-h,3)/C(M,3), M=len(systems), h=membership.sum()
            M, hh = len(systems), int(membership.sum())
            if M >= 3:
                from math import comb
                r3 = 1.0 - (comb(M - hh, 3) / comb(M, 3) if M - hh >= 3 else 0.0)
            else:
                r3 = float(membership.any())
            stats["random_top3"][0] += r3; stats["random_top3"][1] += 1
            stats["uniform"][0] += pop; stats["uniform"][1] += 1
            # most-popular system (static prior top-1) baseline
            pop1 = int(np.argmax(prior))
            stats["pop_top1"][0] += membership[pop1]; stats["pop_top1"][1] += 1
            # recency: the system of the most-recent opponent pick, weighted by prior
            lp = past_picks[-1]
            rec = np.array([int(lp == s["keystone"] or lp in s["enablers"]) for s in systems])
            rtop = int(np.argmax(rec * prior)) if rec.any() else top1
            stats["recency"][0] += membership[rtop]; stats["recency"][1] += 1

        entry = {k: {"rate": v[0] / max(v[1], 1), "n": v[1]} for k, v in stats.items()}
        entry["entropy_by_evidence"] = {str(k): float(np.mean(v)) for k, v in sorted(entropy_by_step.items())[:8]}
        report["splits"][split] = entry
        print(f"[{split}] belief top1 {entry['belief_top1']['rate']:.4f} (pop {entry['pop_top1']['rate']:.4f}) "
              f"top3 {entry['belief_top3']['rate']:.4f} (random3 {entry['random_top3']['rate']:.4f}) "
              f"mass {entry['belief_mass']['rate']:.4f} (uniform {entry['uniform']['rate']:.4f}) "
              f"recency {entry['recency']['rate']:.4f} (n={entry['belief_top1']['n']})", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
