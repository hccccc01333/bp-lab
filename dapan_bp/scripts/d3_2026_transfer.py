# -*- coding: utf-8 -*-
"""D3 addendum: transferability using ONLY 2026 KPL combos (vs 2025-2026 and full)."""
from __future__ import annotations
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'D:/Projects/KPLBPagentRL/dapan_bp/scripts')
from d3_common import (load_kpl_teams, load_fresh_labeled, mine_combos,
                       hero_marginals, combo_label, load_hero_kb, json_dump, OUT)

kb = load_hero_kb()
kpl = load_kpl_teams()
fresh = load_fresh_labeled()  # TRUE team win
fresh_gk = fresh.game_id.str.rsplit('_', n=1).str[0].nunique()

out = {'meta': {'fresh_labeled_games': int(fresh_gk),
                'note': '2026-only KPL combo library; min_n lowered to 12 given 606 games in 2026',
                'win': 'KPL blue_win; fresh via winCamp join'}}


def build_lib(teams, min_n):
    marg = hero_marginals(teams)
    return {f'2:' + '+'.join(map(str, ids)): c
            for (sz, ids), c in mine_combos(teams, sizes=(2,), min_n=min_n, marginal=marg).items()
            if sz == 2}


def transfer(lib, name):
    rows = []
    fmarg = hero_marginals(fresh)
    for key, c in lib.items():
        ids = tuple(c['ids'])
        # evaluate this exact pair in fresh
        mask = fresh.picks.apply(lambda p: set(ids).issubset(set(p)))
        sub = fresh[mask]
        n = len(sub)
        if n == 0:
            continue
        w = int(sub.win.sum())
        wr = w / n
        member_mean = float(np.mean([fmarg[i] for i in ids])) if all(i in fmarg for i in ids) else np.nan
        rows.append(dict(ids=list(ids), label=combo_label(ids, kb),
                         kpl_n=int(c['n']), kpl_wr=round(float(c['wr']), 4),
                         kpl_lift=round(float(c['lift_member']), 4),
                         fresh_n=n, fresh_wr=round(wr, 4),
                         fresh_lift=round(wr - member_mean, 4) if np.isfinite(member_mean) else None))
    t = pd.DataFrame(rows)
    if len(t) == 0:
        return {'name': name, 'n_lib': len(lib), 'n_eval': 0}
    strong = t[t.kpl_lift >= 0.1]  # KPL lift >=0.1 = "strong"
    res = dict(name=name, n_lib=len(lib), n_eval=len(t),
               n_strong=int(len(strong)),
               mean_fresh_wr=round(float(t.fresh_wr.mean()), 4),
               mean_fresh_lift=round(float(t.fresh_lift.dropna().mean()), 4) if t.fresh_lift.notna().any() else None,
               frac_fresh_wr_above_05=round(float((t.fresh_wr > 0.5).mean()), 4),
               corr_kpl_fresh_wr=round(float(t[['kpl_wr','fresh_wr']].corr().iloc[0,1]), 4) if len(t) > 2 else None,
               strong_mean_fresh_lift=round(float(strong.fresh_lift.dropna().mean()), 4) if len(strong) and strong.fresh_lift.notna().any() else None,
               strong_frac_transfer=round(float((strong.fresh_lift > 0).mean()), 4) if len(strong) else None)
    return res


for yr, label, min_n in [(2026, 'KPL_2026', 12), (2025, 'KPL_2025', 20)]:
    lib = build_lib(kpl[kpl.year == yr], min_n)
    out[label] = transfer(lib, label)
lib_25_26 = build_lib(kpl[kpl.year >= 2025], 30)
out['KPL_2025_2026'] = transfer(lib_25_26, 'KPL_2025_2026')

json_dump(out, OUT + '/D3_2026_transfer.json')
print('fresh labeled games', fresh_gk)
for k in ['KPL_2026', 'KPL_2025', 'KPL_2025_2026']:
    print(k, out[k])
