"""Domain-validated binding systems — rebuild belief with REAL strong pairs.

User's domain knowledge (validated from data): real KPL systems are strong
bidirectional pairs, not the lift-mined "keystone+3 enablers" noise:
  盾山+艾琳      P(B|A)=0.73 P(A|B)=0.75 lift 7.1
  小乔+钟馗      P(B|A)=0.29 P(A|B)=0.76 lift 5.7
  鲁班大师+鲁班七号 (2026 sample too small; 鲁班七号 retired)
  ... mine all such pairs from data with a HIGH threshold

CORRECT validation task (not "next pick" — user corrected that BP is not
position-bound): given the opponent's VISIBLE prefix picks, does the belief
predict whether a binding partner appears in their FINAL lineup?
  - At hand t, opponent has picked some heroes.
  - b(pair) = posterior that opponent is building this pair, from visible picks.
  - Predict: does partner B appear in opponent's final 5 picks?
  - Baseline: meta frequency of B (P(B in lineup) unconditional).
  - If b predicts final-lineup membership above baseline, the belief is real
    and useful: I can ban/pick B before the opponent completes the pair.

Mine ALL strong binding pairs from recent data (lift > 4, both directions
meaningful, support >= threshold), then run the validation.
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa

RECENT = "2026-01-01"


def mine_binding_pairs(games, hero_ids, min_lift=4.0, min_support=25):
    idx={h:i for i,h in enumerate(hero_ids)}; H=len(hero_ids)
    rows=[]
    for r in games.itertuples(index=False):
        for arr in (r.picks_blue,r.picks_red):
            s=frozenset(idx[int(h)] for h in arr if int(h) in idx)
            rows.append(s)
    N=len(rows)
    freq=np.zeros(H,int); cooc=np.zeros((H,H),int)
    for s in rows:
        for h in s: freq[h]+=1
        for a,b in combinations(sorted(s),2): cooc[a,b]+=1; cooc[b,a]+=1
    pairs=[]
    for a in range(H):
        for b in range(a+1,H):
            cab=cooc[a,b]
            if cab<min_support: continue
            lift=cab*N/(freq[a]*freq[b]) if freq[a]*freq[b] else 0
            if lift>=min_lift:
                pba=cab/freq[a]; pab=cab/freq[b]
                pairs.append({"a":a,"b":b,"both":cab,"lift":lift,
                              "p_b_given_a":pba,"p_a_given_b":pab,
                              "freq_a":freq[a],"freq_b":freq[b]})
    pairs.sort(key=lambda x:-x["lift"])
    return pairs, freq, rows


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--min-lift",type=float,default=4.0)
    ap.add_argument("--min-support",type=int,default=25)
    ap.add_argument("--out",type=Path,default=Path("reports/binding_belief.json"))
    args=ap.parse_args()

    class A: pass
    a=A(); a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"); a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"); a.ranked_meta=Path("data/processed/camp_ranked_meta.npz"); a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"; a.train_start="2026-08-01"; a.train_end="2026-09-01"; a.val_start="2026-09-01"; a.val_end="2026-10-01"; a.test_start="2026-10-01"; a.test_end="2026-11-01"; a.label_smooth=0.0
    data,table=v27.load_splits(a)
    hero_ids=[int(h) for h in table.hero_ids]; H=len(hero_ids)
    heroes=pd.read_parquet(ROOT/"data/processed/heroes.parquet")
    id2name=dict(zip(heroes.hero_id,heroes.hero_name))
    games=pd.read_parquet(ROOT/"data/processed/games.parquet")
    games=games[(games.ban_count==5)&(games.date>=RECENT)]

    pairs,freq,lineups=mine_binding_pairs(games,hero_ids,args.min_lift,args.min_support)
    print(f"[pairs] mined {len(pairs)} binding pairs (lift>={args.min_lift}, sup>={args.min_support}) from {len(games)} games",flush=True)
    for p in pairs[:12]:
        print(f"  {id2name.get(hero_ids[p['a']],'?'):6s}+{id2name.get(hero_ids[p['b']],'?'):6s} "
              f"lift {p['lift']:.1f} P(B|A) {p['p_b_given_a']:.2f} P(A|B) {p['p_a_given_b']:.2f} both {p['both']}",flush=True)

    # Build per-hero binding map: picked hero -> list of (partner, pair posterior weight)
    bind=defaultdict(list)
    for p in pairs:
        bind[p["a"]].append((p["b"],p["lift"],p["p_b_given_a"]))
        bind[p["b"]].append((p["a"],p["lift"],p["p_a_given_b"]))

    # probability a hero appears in a random lineup (baseline for final-lineup membership)
    p_in_lineup=np.array([freq[h]/len(lineups) for h in range(H)])

    report={"n_games":len(games),"n_pairs":len(pairs),"pairs":[
        {"a":id2name.get(hero_ids[p['a']],'?'),"b":id2name.get(hero_ids[p['b']],'?'),
         "lift":round(float(p['lift']),1),"p_b_given_a":round(float(p['p_b_given_a']),3),"both":int(p['both'])}
        for p in pairs],"splits":{}}

    for split in ("val","test"):
        deck=data[split]; n=len(deck["actions"])
        game_of=[f"{deck['series_ids'][i]}_{deck['game_nos'][i]}" for i in range(n)]
        gd=defaultdict(list)
        for i in range(n): gd[game_of[i]].append(i)
        # for each game+side: ordered pick sequence (BP order) and final set
        seqs={}
        for g,decs in gd.items():
            for side in (0,1):
                seq=[int(deck["actions"][j]) for j in decs if int(deck["sides"][j])==side and deck["kinds"][j]=="pick"]
                seqs[(g,side)]=seq

        hit_s=[]; base_s=[]; hit_early=[]; base_early=[]
        for i in range(n):
            side=int(deck["sides"][i]); opp=1-side; g=game_of[i]
            seq=seqs.get((g,opp),[])
            if len(seq)<2: continue
            # visible picks before hand i
            decs=gd[g]; vis=[int(deck["actions"][j]) for j in decs if j<i and int(deck["sides"][j])==opp and deck["kinds"][j]=="pick"]
            if not vis: continue
            final=set(seq)
            # for each visible pick that has binding partners, predict partner in final lineup
            for h in vis:
                for partner,lift,pba in bind.get(h,[]):
                    if partner in final: hit_s.append(1)
                    else: hit_s.append(0)
                    base_s.append(p_in_lineup[partner])

        if hit_s:
            report["splits"][split]={
                "n_examples":len(hit_s),
                "observed_partner_in_final":float(np.mean(hit_s)),
                "baseline_meta_expected":float(np.mean(base_s)),
                "lift_gain":float(np.mean(hit_s)-np.mean(base_s)),
            }
            e=report["splits"][split]
            print(f"  [{split}] when A visible, partner B in final lineup: {e['observed_partner_in_final']:.3f} "
                  f"vs meta baseline {e['baseline_meta_expected']:.3f} "
                  f"(gain {e['lift_gain']:+.3f}), n={e['n_examples']}",flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":
    main()
