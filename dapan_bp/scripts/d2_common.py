# -*- coding: utf-8 -*-
"""D2 shared utilities. Read-only on source data; writes nothing outside dapan_bp."""
import pandas as pd, numpy as np, os
from scipy import stats
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"
OUTD = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"

ROLES = ["对抗路","中路","打野","游走","发育路"]

def load_peak():
    """Deduped 20-action game blocks. One row per (game,global_order)."""
    df = pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
    df['game_key'] = df['gameSvr'].astype(str)+"_"+df['gameSeq'].astype(str)
    d = df.drop_duplicates(['game_key','global_order'], keep='first').copy()
    d['hero_id'] = d['hero_id'].astype(int)
    d['is_pick'] = (d.kind=='pick')
    d['is_ban']  = (d.kind=='ban')
    d['blue_win'] = (d['winCamp'].astype(str).str.replace('.0','',regex=False)=='1').astype(float)
    # game-level winner: map to team
    gwin = d.groupby('game_key')['blue_win'].first()
    d['team_win'] = np.where(d.team=='blue', d.game_key.map(gwin), 1-d.game_key.map(gwin))
    d['date'] = pd.to_datetime(d['battle_time'], errors='coerce').dt.date
    return d

def game_frame(d):
    """One row per game with masterScore, outcome, date."""
    g = d.groupby('game_key').agg(
        masterScore=('masterScore','first'),
        blue_win=('blue_win','first'),
        ts=('battle_ts','first'),
        date=('date','first'),
        n_ban=('is_ban','sum'), n_pick=('is_pick','sum'),
        player=('player_hash','first'),
    ).reset_index()
    g['date'] = pd.to_datetime(g['date'], errors='coerce')
    return g

def load_fresh():
    return pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))

def load_prior(zero_as_nan=True):
    pr = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
    if zero_as_nan:
        for c in ['all_win_rate','all_pick_rate','all_ban_rate','peak_win_rate','peak_pick_rate',
                  'peak_ban_rate','top_win_rate','top_pick_rate','top_ban_rate','match_win_rate',
                  'match_pick_rate','match_ban_rate']:
            pr[c] = pr[c].replace(0, np.nan)
    return pr

def load_roles():
    r = pd.read_csv(os.path.join(KB,"hero_roles_133.csv"))
    r = r[['hero_id','default_role','alt_roles','kpl_role','confidence']]
    return r

def load_kpl():
    g = pd.read_parquet(os.path.join(BASE,"games.parquet"))
    return g

def wilson(k,n,z=1.96):
    if n==0: return (np.nan,np.nan)
    p=k/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den
    h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return (c-h,c+h)

def corr_ci(x,y,method='pearson',nboot=2000,seed=0):
    """Correlation with bootstrap 95% CI over paired observations."""
    m = np.isfinite(x)&np.isfinite(y)
    x,y = np.asarray(x)[m], np.asarray(y)[m]
    if len(x)<4: return dict(n=len(x), r=np.nan, ci=(np.nan,np.nan), p=np.nan)
    f = stats.pearsonr if method=='pearson' else stats.spearmanr
    r = f(x,y)[0]; p = f(x,y)[1]
    rng=np.random.default_rng(seed)
    bs=[]
    for _ in range(nboot):
        idx=rng.integers(0,len(x),len(x))
        if len(np.unique(x[idx]))<3: continue
        bs.append(f(x[idx],y[idx])[0])
    lo,hi=np.percentile(bs,[2.5,97.5]) if bs else (np.nan,np.nan)
    return dict(n=len(x), r=round(float(r),4), ci=(round(float(lo),4),round(float(hi),4)), p=float(p))

def save_json(obj, path):
    import json
    with open(path,'w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,default=str)

def save_text(lines, path):
    with open(path,'w',encoding='utf-8') as f:
        f.write("\n".join(str(x) for x in lines))
