"""Bootstrap the V29 pick-head migration result (is -0.006 noise?)."""
import os, tempfile, json, sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

tmp = Path(tempfile.mkdtemp(prefix="v29bs_"))
(tmp/'data'/'processed').mkdir(parents=True)
(tmp/'data'/'processed'/'prematch_games_raw.jsonl').write_text('', encoding='utf-8')
os.environ['KPL_SOURCE_ROOT'] = str(tmp)
from research.baselines import V29NPPolicy
from kplbp.bench.tasks import DecisionTask, TaskSpec, lagged_snapshot_date
from kplbp.env.draft import DraftState
from research.v5.pick1_game_theory import Pick1GameTheory

RNG = np.random.default_rng(42)
p = V29NPPolicy(ckpt_dir=Path('runs'), device='cpu').fit()
table = p.stack.runtime.table
heroes = pd.read_parquet('data/processed/heroes.parquet')
name2id = {str(k):int(v) for k,v in zip(heroes['hero_name'],heroes['hero_id']) if int(v) in set(table.hero_ids)}
hid = tuple(int(h) for h in table.hero_ids)
gt = Pick1GameTheory(hid)
spec = TaskSpec(name='v29bs', bo=3, ban_count=4, global_bp=True, split='test',
                as_of_date='2026-11-30', seed=42)
con = sqlite3.connect('<scrim-project>/data/training.sqlite3')
rows=[]
for bid, body in con.execute('SELECT id, body FROM channels'):
    d=json.loads(body); bp=d['sources']['camp']['bp']; de=bp.get('draftEvents') or []
    if len(de)!=18 or bp.get('ruleProfile')!='draft-18': continue
    state=DraftState(hero_table=table, rules_ban_count=4, fearless=False, bo=3, game_index=1)
    first=str(bp.get('firstPick','left')); c2s={'1':'blue','2':'red'} if first=='left' else {'1':'red','2':'blue'}
    for e in de:
        step=int(e['order'])-1; side=c2s[str(e['camp'])]
        a=name2id.get(str(e['hero']))
        if a is None: continue
        if e['action']=='pick' and (4<=step<=9 or 14<=step<=17):
            mask=state.legal_mask().copy(); pos=state._hero_pos[int(a)]
            if pos is None: 
                pass
            else:
                if not mask[pos]: mask[pos]=True
                task=DecisionTask(spec=spec, decision_id=f'{bid}-s{step}', series_id=f'scrim-{bid}',
                    league_id='SCRIM', side=side, phase='pick', game_index=1, hand_index=step,
                    bo=3, ban_count=4, as_of_date='2026-11-30',
                    snapshot_date=lagged_snapshot_date('2026-11-30',spec.snapshot_lag_days),
                    expert_hero_id=int(a), expert_index=int(pos), legal_mask=mask,
                    state=state.clone(), meta={})
                bump=2.0*gt.component(task,'hide_core_early')+1.0*gt.component(task,'lane_swap')
                pred=p.predict(task)
                ids=list(pred.candidate_ids); probs=np.maximum(np.array(pred.scores),1e-12)
                b=np.array([bump[task.state._hero_pos[int(h)]] for h in ids])
                s0=np.log(probs); s2=s0+b
                h0=int(a in [ids[i] for i in np.argsort(-s0)[:3]])
                h2=int(a in [ids[i] for i in np.argsort(-s2)[:3]])
                rows.append((f'scrim-{bid}', h0, h2))
        if e['action']=='pick': state.picks(side).append(int(a))
        else: state.bans(side).append(int(a))
        state.step+=1
series=sorted(set(r[0] for r in rows))
print('n',len(rows),'raw',np.mean([r[1] for r in rows]),'v2',np.mean([r[2] for r in rows]))
dif=[]
for _ in range(3000):
    pick=set(RNG.choice(series,size=len(series),replace=True))
    idx=[i for i,r in enumerate(rows) if r[0] in pick]
    dif.append(np.mean([rows[i][2]-rows[i][1] for i in idx]))
dif=np.array(dif); lo,hi=np.percentile(dif,[2.5,97.5])
print(f'v2-raw pick bootstrap: mean={dif.mean():+.4f} CI[{lo:+.4f},{hi:+.4f}]')
Path('reports/v5_v29_migration_bootstrap.md').write_text(json.dumps({
    'scope':'PICK-ONLY v29np migration bootstrap; EXPLORATORY; no claim',
    'n':len(rows),'delta_mean':float(dif.mean()),'ci_low':float(lo),'ci_high':float(hi),
},ensure_ascii=False,indent=2),encoding='utf-8')
