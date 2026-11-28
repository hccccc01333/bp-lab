"""Decisive diagnostic: does picking a keystone predict the NEXT pick being an enabler?

Separates two failure causes of the belief layer:
  (A) system definition invalid — mined systems are not what coaches build
  (B) update mechanism wrong — systems are real but duo-likelihood misses it

This test removes the update mechanism entirely and asks the raw question:
    P(next opponent pick ∈ enablers(S) | opponent just picked keystone(S))
vs base rate:
    P(a random pick ∈ enablers(S)) under version-aligned meta

If even this direct conditional cannot beat the base rate, the "system" concept
itself carries no signal for next-pick prediction (cause A), and no belief update
scheme can rescue it for THIS validation task.
"""
from __future__ import annotations
import os
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
from evaluate_camp_relation_prior import load_relation_matrices  # noqa

def main():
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
    v2 = json.loads(Path("reports/opponent_belief_v2.json").read_text(encoding="utf-8"))
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    id_to_name = dict(zip(heroes["hero_id"], heroes["hero_name"]))
    hero_ids = [int(h) for h in table.hero_ids]
    H = len(hero_ids); idx = {h:i for i,h in enumerate(hero_ids)}
    counter, duo, trio, _ = load_relation_matrices(Path("data/processed/camp_hero_relations_ui.jsonl"), hero_ids, name_to_id)

    report = {}
    for mode in ("freq", "support"):
        syss = v2["modes"][mode]["systems"]
        # map system keystone/enabler names -> table indices
        S = []
        for sy in syss:
            k = sy["keystone"]; es = sy["enablers"]
            if k not in name_to_id: continue
            ki = idx.get(name_to_id[k])
            ei = [idx.get(name_to_id[e]) for e in es if e in name_to_id and idx.get(name_to_id[e]) is not None]
            if ki is not None and ei: S.append((ki, ei, k))
        keystone_idx = {k: (ei, name) for k, ei, name in S}
        # base rate: fraction of all picks that are in ANY enabler set
        all_enab = set(e for _, ei, _ in S for e in ei)
        report[mode] = {}
        for split in ("val", "test"):
            deck = data[split]; n = len(deck["actions"])
            game_of = [f"{deck['series_ids'][i]}_{deck['game_nos'][i]}" for i in range(n)]
            gd = defaultdict(list)
            for i in range(n): gd[game_of[i]].append(i)
            hit = []; base = []; n_ex = 0
            # iterate opponents' pick sequences per game
            for g, decs in gd.items():
                for side in (0, 1):
                    seq = [int(deck["actions"][j]) for j in decs
                           if int(deck["sides"][j])==side and deck["kinds"][j]=="pick"]
                    for t in range(len(seq)-1):
                        cur, nxt = seq[t], seq[t+1]
                        if cur in keystone_idx:
                            ei, name = keystone_idx[cur]
                            hit.append(int(nxt in ei)); base.append(int(nxt in all_enab)); n_ex += 1
            if not hit:
                report[mode][split] = {"n":0}; continue
            entry = {"n": n_ex,
                     "p_next_is_enabler": round(float(np.mean(hit)),4),
                     "p_next_in_any_enabler": round(float(np.mean(base)),4),
                     "enabler_pool_size": len(all_enab)}
            report[mode][split] = entry
            print(f"[{mode}/{split}] n={n_ex} P(next∈enablers|keystone)={entry['p_next_is_enabler']:.4f} "
                  f"vs P(next∈any-enabler)={entry['p_next_in_any_enabler']:.4f} "
                  f"pool={len(all_enab)}", flush=True)
    Path("reports/opponent_system_diagnostic.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")

if __name__ == "__main__":
    main()
