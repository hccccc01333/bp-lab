# -*- coding: utf-8 -*-
"""D2: diagnose KPL 5-role coverage discrepancy vs claimed 92.7%."""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *
L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

roles=load_roles(); kpl=load_kpl(); d=load_peak()
rmap=roles.set_index('hero_id')['default_role'].to_dict()
kmap=roles.set_index('hero_id')['kpl_role'].to_dict()

def lst(x):
    if isinstance(x,(list,tuple,np.ndarray)): return list(x)
    if isinstance(x,str):
        try: return eval(x)
        except: return []
    return []

def cov_table(mp,label):
    rows=[]
    for _,r in kpl.iterrows():
        for side in ['blue','red']:
            hs=[int(h) for h in lst(r[f'picks_{side}'])]
            rs=set(mp.get(h) for h in hs if mp.get(h) in ROLES)
            rows.append(dict(n=len(rs), nrole_game=None, y=r.year, side=side))
    t=pd.DataFrame(rows)
    p(f" {label}: n={len(t)} full5={np.mean(t.n==5):.4f} dist={dict(t.n.value_counts().sort_index())}")
    # whole game (union both teams)
    rows2=[]
    for _,r in kpl.iterrows():
        hs=[int(h) for h in lst(r['picks_blue'])+lst(r['picks_red'])]
        rs=set(mp.get(h) for h in hs if mp.get(h) in ROLES)
        rows2.append(len(rs))
    t2=pd.Series(rows2)
    p(f"   whole-game union full5={np.mean(t2==5):.4f} dist={dict(t2.value_counts().sort_index())}")
    return t

p("== KPL mapping coverage checks ==")
allh=set()
for col in ['picks_blue','picks_red']:
    for x in kpl[col]: allh.update(int(h) for h in lst(x))
p("distinct KPL hero ids:",len(allh),"in roles_133:",len(allh & set(rmap)))
p("missing ids:",sorted(allh-set(rmap))[:60])
p("roles_133 kpl_role values:",roles.kpl_role.value_counts().to_dict())

p("\n== per-team coverage with different maps ==")
t1=cov_table(rmap,"default_role")
t2=cov_table(kmap,"kpl_role")

p("\n== dapan pick hero ids in roles map ==")
ph=set(d[d.is_pick].hero_id)
p("dapan pick heroes:",len(ph),"in map:",len(ph&set(rmap)))

# check heroes.parquet role for missing KPL ids
heroes=pd.read_parquet(os.path.join(BASE,'heroes.parquet'))
hrmap=heroes.set_index('hero_id')['role'].to_dict()
p("\n heroes.parquet role counts:",heroes.role.value_counts().to_dict())
p(" KPL ids in heroes.parquet:",len(allh&set(hrmap)))
t3=cov_table({k:v for k,v in hrmap.items() if v in ROLES},"heroes.parquet role")

# 2025-26 subset with kpl_role
p("\n== recent (2025+) per-team with kpl_role ==")
sub=pd.DataFrame([dict(n=len(set(kmap.get(int(h)) for h in lst(r[f'picks_{s}']) if kmap.get(int(h)) in ROLES)))
                  for _,r in kpl[kpl.year>=2025].iterrows() for s in ['blue','red']])
p(" n=",len(sub),"full5=",np.mean(sub.n==5),"dist",dict(sub.n.value_counts().sort_index()))

with open(os.path.join(OUTD,"D2_role_diag.txt"),"w",encoding="utf-8") as f: f.write("\n".join(L))
print("done")
