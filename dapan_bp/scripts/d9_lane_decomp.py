# -*- coding: utf-8 -*-
"""D9 Audit 1b: decompose WHY table-lane caliber lifts reproduction.
Is it (a) lane assignment for mining, or (b) which 91m entries get included?
Also McNemar paired test on common entries.
"""
from __future__ import annotations
import os
from collections import defaultdict
import numpy as np
import pandas as pd
from scipy import stats

import d9_lane_audit as A  # reuses parsed entries, maps, mine_matchups, fresh data
from d3_common import OUT, json_dump

LANES = A.LANES
fresh = A.fresh
d3map = A.CALIBERS["d3_kpl_role_hybrid"]
tblmap = A.CALIBERS["table_lane_multi"]
entries = A.entries91

def repro_rows(teams, lmap, entry_filter):
    mu = A.mine_matchups(teams, lmap)
    rows = []
    for e in entries:
        s, o, ln = e["subject"], e["opp"], e["lane"]
        if not entry_filter(e, s, o, ln):
            continue
        if ln not in lmap.get(s, ()) or ln not in lmap.get(o, ()):
            continue
        v = mu.get((s, o))
        if not v or v["n"] == 0:
            continue
        rows.append(dict(key=(s, o, ln), subject=e["subject_name"], opp=e["opp_name"],
                         direction=e["direction"], n=v["n"], wr=v["wr"],
                         rep=int((v["wr"] > 0.5) if e["direction"] == "good" else (v["wr"] < 0.5))))
    return pd.DataFrame(rows)

def d3_filter(e, s, o, ln):
    return ln in d3map.get(s, ()) and ln in d3map.get(o, ())

def all_filter(e, s, o, ln):
    return True

# D3 entry set (by D3 hero filter) and table entry set (all with table lane map)
d3set = repro_rows(fresh, d3map, d3_filter)
tblset = repro_rows(fresh, tblmap, all_filter)
d3_keys = set(d3set.key)
tbl_keys = set(tblset.key)
common = d3_keys & tbl_keys
print("D3 entries", len(d3set), "table entries", len(tblset), "common keys", len(common),
      "table-only", len(tbl_keys - d3_keys), "d3-only", len(d3_keys - tbl_keys))

# A) table-lane MINING but D3 entry selection: what does the map alone do?
map_only = repro_rows(fresh, tblmap, lambda e, s, o, ln: (s, o, ln) in d3_keys)
print("A) table map + D3 entry set: n=%d rate=%.4f" % (len(map_only), map_only.rep.mean()))
# B) D3 map but table entry selection (where possible)
map_d3_on_tbl = repro_rows(fresh, d3map, lambda e, s, o, ln: (s, o, ln) in tbl_keys)
print("B) D3 map + table entry set: n=%d rate=%.4f" % (len(map_d3_on_tbl), map_d3_on_tbl.rep.mean()))
# C) on common keys: D3 map vs table map
com_d3 = map_d3_on_tbl[map_d3_on_tbl.key.isin(common)]
com_tbl = map_only[map_only.key.isin(common)]
print("C) common keys: D3 map rate=%.4f (n=%d), table map rate=%.4f (n=%d)" %
      (com_d3.rep.mean(), len(com_d3), com_tbl.rep.mean(), len(com_tbl)))
# D) extra entries only in table set (where 91m lane != kpl_role)
extra = tblset[~tblset.key.isin(d3_keys)]
print("D) table-only extra entries: n=%d rate=%.4f" % (len(extra), extra.rep.mean() if len(extra) else float('nan')))
# E) D3-only entries
onlyd3 = d3set[~d3set.key.isin(tbl_keys)]
print("E) D3-only entries: n=%d rate=%.4f" % (len(onlyd3), onlyd3.rep.mean() if len(onlyd3) else float('nan')))

# McNemar on common keys (paired reproduction indicator)
m = pd.DataFrame({"key": list(common)})
d3_rep = dict(zip(com_d3.key, com_d3.rep))
tb_rep = dict(zip(com_tbl.key, com_tbl.rep))
m["d3"] = m.key.map(d3_rep)
m["tb"] = m.key.map(tb_rep)
m = m.dropna()
b = int(((m.d3 == 1) & (m.tb == 0)).sum())
c = int(((m.d3 == 0) & (m.tb == 1)).sum())
from scipy.stats import binomtest
pmc = binomtest(b, b + c, 0.5).pvalue if (b + c) else None
print("McNemar common keys: table-only-reproduced=%d d3-only-reproduced=%d p=%s" % (c, b, pmc))

# save compact summary
res = dict(n_d3=len(d3set), n_tbl=len(tblset), n_common=len(common),
           map_only_n=len(map_only), map_only_rate=float(map_only.rep.mean()),
           map_d3_on_tbl_n=len(map_d3_on_tbl), map_d3_on_tbl_rate=float(map_d3_on_tbl.rep.mean()),
           common_d3_rate=float(com_d3.rep.mean()), common_tbl_rate=float(com_tbl.rep.mean()),
           extra_n=len(extra), extra_rate=float(extra.rep.mean()) if len(extra) else None,
           onlyd3_n=len(onlyd3), onlyd3_rate=float(onlyd3.rep.mean()) if len(onlyd3) else None,
           mcnemar_b=b, mcnemar_c=c, mcnemar_p=float(pmc) if pmc is not None else None)
json_dump(res, os.path.join(OUT, "findings", "D9_lane_decomp.json"))
