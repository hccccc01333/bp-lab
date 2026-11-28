# -*- coding: utf-8 -*-
"""D8 step 1: reproduce D2 popularity baseline exactly, then re-baseline under strict split."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from d8_common import (load_games, split_games, baseline_ranklists, evaluate_rankings,
                       paired_bootstrap, save_json, FIND)

games, allh = load_games()
ext_dummy = {}
out = {"meta": dict(games=len(games), hero_pool=len(allh),
                    window=[str(min(g["date"] for g in games)), str(max(g["date"] for g in games))],
                    setup="fixed global_order prefix; candidate = 133 heroes minus visible ban/pick; "
                          "rank by TRAIN-only pick frequency (smoothed (cnt+0.5)/n_train); "
                          "ties broken by ascending hero_id, same as D2.")}

for mode in ["d2", "strict"]:
    tr, te, va = split_games(games, mode)
    trg = [g for g in games if g["game_key"] in tr]
    ntr = len(trg)
    cnt = {}
    for g in trg:
        for a in g["actions"]:
            if a["kind"] == "pick":
                cnt[a["hero_id"]] = cnt.get(a["hero_id"], 0) + 1
    pop = {h: (cnt.get(h, 0) + 0.5) / ntr for h in allh}
    # D2 original also had a ban-pop and full-data oracle; report as aux
    bcnt = {}
    for g in trg:
        for a in g["actions"]:
            if a["kind"] == "ban":
                bcnt[a["hero_id"]] = bcnt.get(a["hero_id"], 0) + 1
    bpop = {h: (bcnt.get(h, 0) + 0.5) / ntr for h in allh}
    allcnt = {}
    for g in games:
        for a in g["actions"]:
            if a["kind"] == "pick":
                allcnt[a["hero_id"]] = allcnt.get(a["hero_id"], 0) + 1
    oracle = {h: (allcnt.get(h, 0) + 0.5) / len(games) for h in allh}

    rk, tg = baseline_ranklists(games, te, pop, kinds=("pick",))
    res = evaluate_rankings(rk, tg)
    rkb, tgb = baseline_ranklists(games, te, bpop, kinds=("ban",))
    resb = evaluate_rankings(rkb, tgb)
    rko, _ = baseline_ranklists(games, te, oracle, kinds=("pick",))
    reso = evaluate_rankings(rko, tg)
    # paired bootstrap: pop vs oracle (leak upper bound) and ban-pop baseline
    boot = paired_bootstrap(res["per"], reso["per"], nboot=1000)
    out[mode] = dict(split=dict(train=ntr, val=len(va), test=len(te),
                                train_window=[str(min(g["date"] for g in trg)), str(max(g["date"] for g in trg))],
                                test_window=[str(min(g["date"] for g in games if g["game_key"] in te)),
                                             str(max(g["date"] for g in games if g["game_key"] in te))]),
                     pick_baseline={k: v for k, v in res.items() if k != "per"},
                     ban_baseline={k: v for k, v in resb.items() if k != "per"},
                     oracle_all_data={k: v for k, v in reso.items() if k != "per"},
                     pop_vs_oracle_bootstrap=boot)
    print(f"[{mode}] train={ntr} test={len(te)} pick: Top1={res['top1']:.4f} Top3={res['top3']:.4f} "
          f"MRR={res['mrr']:.4f} NDCG10={res['ndcg10']:.4f} n={res['n']}")
    print(f"   ban: Top1={resb['top1']:.4f} Top3={resb['top3']:.4f} n={resb['n']}; "
          f"oracle(full-data pop): Top1={reso['top1']:.4f} Top3={reso['top3']:.4f}")
    print("   by step:", {k: v["top1"] for k, v in res["by_step"].items()})

save_json(out, os.path.join(FIND, "D8_baseline.json"))
print("WROTE", os.path.join(FIND, "D8_baseline.json"))
