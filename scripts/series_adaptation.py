"""Series-level metrics: adaptation across game order (decision unit = big match).

Findings to validate rigorously:
  - ban Top-3 rises monotonically with game number (0.47 -> 0.80)
  - pick Top-3 flat (~0.45-0.49)
  - cross-game features add nothing because base logits already encode this

This script:
  1. Train a series-level bootstrap on Top-3 by game_no (correct unit = series)
  2. Test the adaptation trend: game1 vs game-late, paired within the SAME series
     (each series' early games vs its late games) — controls for series difficulty
  3. Cross-game feature lift at each game, with series CI (already in step 2,
     summarized here)
  4. Joint "big match" metric: fraction of series where the agent gets >=k of
     the coach's actual bans right across ALL games of the series.
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from series_level_ci import paired_cluster_delta  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps",type=Path,default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out",type=Path,default=Path("reports/series_adaptation.json"))
    args=ap.parse_args()

    class A: pass
    a=A(); a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"); a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"); a.ranked_meta=Path("data/processed/camp_ranked_meta.npz"); a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"; a.train_start="2026-08-01"; a.train_end="2026-09-01"; a.val_start="2026-09-01"; a.val_end="2026-10-01"; a.test_start="2026-10-01"; a.test_end="2026-11-01"; a.label_smooth=0.0
    data,table=v27.load_splits(a)
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(args.caps)
    deck=data["test"]

    report={"phases":{}}
    for phase,ps in PHASES.items():
        rows=v32.build_rows(rows_all["test"],deck,table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="")
        ckpt=Path("runs/selector_v29_ens_ban.pt") if phase=="ban" else Path("runs/selector_v29np_ens_pick.pt")
        scores=v32.score_v31(ckpt,rows,phase)
        h1,h3=v27.rank_metrics(rows,scores)
        ser=[str(deck["series_ids"][r["di"]]) for r in rows]
        gno=[int(deck["game_nos"][r["di"]]) for r in rows]

        # 1. Top-3 by game_no with series-level CI
        by_game={}
        for g in sorted(set(gno)):
            m=np.array([x==g for x in gno])
            if m.sum()<20: continue
            bygame_series=defaultdict(list)
            for s,h in zip(np.array(ser)[m],h3[m]): bygame_series[s].append(h)
            boots=[]
            rng=np.random.default_rng(0); ss=sorted(bygame_series)
            for _ in range(3000):
                idx=rng.integers(0,len(ss),len(ss))
                boots.append(np.concatenate([bygame_series[ss[i]] for i in idx]).mean())
            by_game[str(g)]={"n_hands":int(m.sum()),"n_series":len(bygame_series),
                             "top3":float(h3[m].mean()),
                             "ci95":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))]}

        # 2. paired within-series: early games (<=2) vs late games (>=4)
        byser_early=defaultdict(list); byser_late=defaultdict(list)
        for s,g,h in zip(ser,gno,h3):
            if g<=2: byser_early[s].append(h)
            if g>=4: byser_late[s].append(h)
        common=sorted(set(byser_early)&set(byser_late))
        # compare per-series MEANS (early vs late have different hand counts)
        early_means=np.array([np.mean(byser_early[s]) for s in common])
        late_means=np.array([np.mean(byser_late[s]) for s in common])
        dvec=late_means-early_means
        rng=np.random.default_rng(0)
        boots=np.array([dvec[rng.integers(0,len(dvec),len(dvec))].mean() for _ in range(3000)])
        delta={"delta":float(dvec.mean()),
               "ci95":[float(np.quantile(boots,.025)),float(np.quantile(boots,.975))],
               "n_series":len(common)}
        n_common=len(common)

        # 3. joint big-match metric: per series, fraction of hands in all games
        #    where coach's action in top3; report distribution
        byser_all=defaultdict(list)
        for s,h in zip(ser,h3): byser_all[s].append(h)
        series_means=np.array([np.mean(v) for v in byser_all.values()])
        joint={"n_series":len(series_means),
               "mean_series_top3":float(series_means.mean()),
               "median":float(np.median(series_means)),
               "p10":float(np.quantile(series_means,.1)),
               "p90":float(np.quantile(series_means,.9)),
               "frac_series_above_0.5":float((series_means>=0.5).mean())}

        report["phases"][phase]={"by_game_no":by_game,
            "early_vs_late_delta_top3":delta,"n_series_early_late":n_common,
            "joint_big_match":joint}
        print(f"\n[{phase}] Top-3 by game_no:",flush=True)
        for g,v in by_game.items():
            print(f"  game {g}: {v['top3']:.3f} CI[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] "
                  f"(n={v['n_hands']} hands, {v['n_series']} series)",flush=True)
        print(f"  late-early (within series, n={n_common}): {delta['delta']*100:+.2f}pp "
              f"CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]",flush=True)
        print(f"  joint big-match: mean series top3 {joint['mean_series_top3']:.3f}, "
              f"p10 {joint['p10']:.3f} p90 {joint['p90']:.3f}, "
              f"frac series>=0.5 {joint['frac_series_above_0.5']:.3f}",flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
