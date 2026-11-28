"""Explicit cross-game features -> selector (BO-series decision unit).

The base logits encode series state implicitly (replay_series uses fearless,
used pools, series_score).  This adds them EXPLICITLY to the selector's candidate
features, so the selector can use them directly rather than hoping they survive
compression into logits.

Features:
  decision-level (broadcast to all candidates in a row), oriented to acting side:
    game_no/7, bo/7, score_before_diff (own-opp)/bo, own_score/bo, opp_score/bo,
    own_used_frac, opp_used_frac, prev_game_won (acting side), is_decider
  candidate-level:
    hero in own_used (fearless-blocked for own), hero in opp_used

A/B: control (deployed 58/30 dims) vs +crossgame, same arch/loss/seeds, series-
level paired CI.  Also stratify by game_no to see adaptation effects.
"""
from __future__ import annotations
import os
import argparse, copy, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from series_level_ci import paired_cluster_delta  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def build_series_context(games, hero_ids):
    """(series_id, game_no) -> dict of prior-game state (before this game)."""
    idx = {h: i for i, h in enumerate(hero_ids)}
    ctx = {}
    for sid, ser in games.groupby("match_id", sort=False):
        ser = ser.sort_values("game_no")
        blue_used, red_used = set(), set()
        prev_blue_win = None
        for r in ser.itertuples(index=False):
            gno = int(r.game_no)
            bs = r.series_score_blue_before if not pd.isna(r.series_score_blue_before) else 0
            rs = r.series_score_red_before if not pd.isna(r.series_score_red_before) else 0
            ctx[(str(sid), gno)] = {
                "bo": int(r.bo) if not pd.isna(r.bo) else 5,
                "blue_score": int(bs), "red_score": int(rs),
                "blue_used": set(blue_used), "red_used": set(red_used),
                "prev_blue_win": prev_blue_win,
                "blue_team": str(r.blue_team_id), "red_team": str(r.red_team_id),
            }
            # update pools with this game's picks (fearless)
            for h in r.picks_blue:
                if int(h) in idx: blue_used.add(idx[int(h)])
            for h in r.picks_red:
                if int(h) in idx: red_used.add(idx[int(h)])
            prev_blue_win = 1 if r.blue_win == 1 else 0
    return ctx


def add_crossgame(rows, deck, ctx, hero_ids):
    out = []
    for r in rows:
        di = r["di"]
        sid = str(deck["series_ids"][di]); gno = int(deck["game_nos"][di])
        side = int(deck["sides"][di])  # 0=blue, 1=red (acting side)
        c = ctx.get((sid, gno))
        if c is None:
            # no context: append zeros
            base_extra = np.zeros(9, dtype=np.float32)
            cand_extra = np.zeros((len(r["cand"]), 2), dtype=np.float32)
        else:
            own_used = c["blue_used"] if side == 0 else c["red_used"]
            opp_used = c["red_used"] if side == 0 else c["blue_used"]
            own_score = c["blue_score"] if side == 0 else c["red_score"]
            opp_score = c["red_score"] if side == 0 else c["blue_score"]
            bo = max(c["bo"], 1)
            prev_win = 0.0
            if c["prev_blue_win"] is not None:
                prev_win = 1.0 if (c["prev_blue_win"] == 1) == (side == 0) else 0.0
            base_extra = np.array([
                gno / 7.0, bo / 7.0,
                own_score / bo, opp_score / bo, (own_score - opp_score) / bo,
                len(own_used) / 5.0, len(opp_used) / 5.0,
                prev_win, 1.0 if gno >= bo - 1 else 0.0,  # is_decider
            ], dtype=np.float32)
            cand_extra = np.array([[1.0 if hc in own_used else 0.0, 1.0 if hc in opp_used else 0.0]
                                   for hc in r["cand"]], dtype=np.float32)
        extra = np.concatenate([np.tile(base_extra, (len(r["cand"]), 1)), cand_extra], axis=1)
        out.append({**r, "x": torch.cat([r["x"], torch.tensor(extra)], dim=1)})
    return out


def fit(model, tr, va, args):
    x,y,pad = v27.pack(tr); vx,vy,vpad = v27.pack(va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best=(float('inf'),None); stale=0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = v27.listwise_loss(model(x,pad), y, pad, args.label_smooth)
        loss.backward(); opt.step()
        if ep%5==0:
            model.eval()
            with torch.no_grad(): vl=float(v27.listwise_loss(model(vx,vpad),vy,vpad,args.label_smooth))
            if vl<best[0]: best,stale=(vl,copy.deepcopy(model.state_dict())),0
            else:
                stale+=5
                if stale>=50: break
    if best[1]: model.load_state_dict(best[1])
    model.eval(); return model


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache",type=Path,default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps",type=Path,default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--epochs",type=int,default=160)
    ap.add_argument("--lr",type=float,default=1e-3); ap.add_argument("--wd",type=float,default=1e-3)
    ap.add_argument("--label-smooth",type=float,default=0.0)
    ap.add_argument("--seeds",type=int,nargs="+",default=[42,43,44,45])
    ap.add_argument("--phase",choices=["ban","pick","both"],default="both")
    ap.add_argument("--out",type=Path,default=Path("reports/crossgame_features.json"))
    args=ap.parse_args()
    torch.set_num_threads(4)

    class A: pass
    a=A(); a.meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"); a.patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"); a.ranked_meta=Path("data/processed/camp_ranked_meta.npz"); a.raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"; a.train_start="2026-08-01"; a.train_end="2026-09-01"; a.val_start="2026-09-01"; a.val_end="2026-10-01"; a.test_start="2026-10-01"; a.test_end="2026-11-01"; a.label_smooth=0.0
    data,table=v27.load_splits(a)
    hero_ids=[int(h) for h in table.hero_ids]
    rows_all=torch.load(args.rows_cache,map_location="cpu",weights_only=False)["rows"]["wide"]
    caps,_=v31.load_caps(args.caps)
    games=pd.read_parquet(ROOT/"data/processed/games.parquet")
    games=games[(games.ban_count==5)&(games.date>="2024-10-01")]
    ctx=build_series_context(games,hero_ids)
    print(f"[ctx] built context for {len(ctx)} (series,game) pairs",flush=True)

    report={"seeds":args.seeds,"phases":{}}
    phases=[("ban",{0,2}),("pick",{1,3})] if args.phase=="both" else ([("ban",{0,2})] if args.phase=="ban" else [("pick",{1,3})])
    for phase,ps in phases:
        base={k:v32.build_rows(rows_all[k],data[k],table,ps,phase,use_caps=(phase=="ban"),caps=caps if phase=="ban" else None,use_phase=False,prior=None,phase_mode="") for k in ("train","val","test")}
        plus={k:add_crossgame(base[k],data[k],ctx,hero_ids) for k in ("train","val","test")}
        arch="attn" if phase=="ban" else "mlp"
        # series clusters for test
        ser_test=[str(data["test"]["series_ids"][r["di"]]) for r in base["test"]]
        arms={}
        for arm,rows in (("control",base),("plus_cross",plus)):
            allsc=[];perseed=[]
            for sd in args.seeds:
                torch.manual_seed(sd*100+v27.PHASE_SEED_OFFSET[phase]);np.random.seed(sd)
                m=v27.SetAttentionRanker(rows["train"][0]["x"].shape[1]) if arch=="attn" else v27.MaskedMLP(rows["train"][0]["x"].shape[1])
                m=fit(m,rows["train"],rows["val"],args)
                sc=v27.score_rows("torch",m,rows["test"]);allsc.append(sc)
                h1,h3=v27.rank_metrics(rows["test"],sc)
                perseed.append({"seed":sd,"top1":float(h1.mean()),"top3":float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}",flush=True)
            ens=[np.mean([s[i] for s in allsc],axis=0) for i in range(len(rows["test"]))]
            e1,e3=v27.rank_metrics(rows["test"],ens)
            arms[arm]={"per_seed":perseed,"ens_top1":float(e1.mean()),"ens_top3":float(e3.mean()),"h3":e3,"h1":e1}
        # clustered paired delta
        byser_c=defaultdict(list); byser_a=defaultdict(list)
        for s,h in zip(ser_test,arms["control"]["h3"]): byser_c[s].append(h)
        for s,h in zip(ser_test,arms["plus_cross"]["h3"]): byser_a[s].append(h)
        common=sorted(set(byser_c)&set(byser_a))
        delta=paired_cluster_delta([np.array(byser_c[s]) for s in common],[np.array(byser_a[s]) for s in common])
        # by game_no stratification (top3 of control vs plus)
        game_no=[int(data["test"]["game_nos"][r["di"]]) for r in base["test"]]
        bygame={}
        for g in sorted(set(game_no)):
            m=np.array([gg==g for gg in game_no])
            if m.sum()<20: continue
            bygame[str(g)]={"n":int(m.sum()),
                            "control":float(arms["control"]["h3"][m].mean()),
                            "plus_cross":float(arms["plus_cross"]["h3"][m].mean())}
        report["phases"][phase]={"d_in":base["train"][0]["x"].shape[1],
            "arms":{k:{kk:vv for kk,vv in v.items() if kk not in ("h3","h1")} for k,v in arms.items()},
            "paired_series_delta_top3":delta,"by_game_no":bygame}
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +cross t3 {arms['plus_cross']['ens_top3']:.4f} "
              f"| series d {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]",flush=True)
        print(f"  [{phase}] by game_no: "+", ".join(f"g{g}:{v['control']:.3f}->{v['plus_cross']:.3f}" for g,v in bygame.items()),flush=True)

    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"[out] {args.out}")


if __name__=="__main__":main()
