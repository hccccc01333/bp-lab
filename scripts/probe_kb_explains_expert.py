"""Cheap diagnostic: do KB relations actually explain the expert's BP choice?

If the expert's chosen candidate has systematically MORE favorable KB relations
(counters enemy / partners ally) than a random candidate in the same pool, then
KB-grounded reasoning has a real signal to learn. If not, a CoT 'reason' built
from the KB would be a fabricated causal story and cannot improve generalization.

Pure data computation, no GPU, ~seconds.
"""
import sys, json, random, re
from pathlib import Path
from collections import defaultdict
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import train_llm_bp_lora_v3 as V
import numpy as np

# KB index
kb = [json.loads(l) for l in open('data/kb/hero_relation_decision_priors_v1.jsonl', encoding='utf-8')]
kb_index = {}
for r in kb:
    key = (int(r['source_hero_id']), int(r['other_hero_id']), r['relation'])
    kb_index[key] = True

# hero name -> id for parsing state text
from kplbp.paths import HEROES_PARQUET
import pandas as pd
heroes = pd.read_parquet(HEROES_PARQUET)
name2id = dict(zip(heroes['hero_name'].astype(str), heroes['hero_id'].astype(int)))

BLUE_PICK = re.compile(r'蓝方已Pick：([^\n。]+)')
RED_PICK = re.compile(r'红方已Pick：([^\n。]+)')

def parse_ids(prompt, regex):
    m = regex.search(prompt)
    if not m: return []
    names = [x.strip() for x in m.group(1).split('、') if x.strip() and x.strip() != '无']
    return [name2id[n] for n in names if n in name2id]

def rel_score(cand_id, enemy_ids, ally_ids):
    """+1 per 'counters enemy' or 'partners ally'; -1 per 'countered_by enemy'."""
    s = 0
    for e in enemy_ids:
        if (cand_id, e, 'counters') in kb_index: s += 1
        if (cand_id, e, 'countered_by') in kb_index: s -= 1
    for a in ally_ids:
        if (cand_id, a, 'partner') in kb_index: s += 1
    return s

recs = V.load_records(Path('data/processed/llm_bp_dataset.jsonl'))
# only pick phases (1,3) where enemy/ally context exists
expert_scores = []
rand_scores = []
covered = 0
rng = random.Random(0)
for r in recs:
    if r['phase'] not in (1, 3): continue
    prompt = r['prompt']
    blue = parse_ids(prompt, BLUE_PICK)
    red = parse_ids(prompt, RED_PICK)
    if not blue and not red: continue
    # determine acting side by which side just picked (heuristic: side with fewer picks is acting)
    # Enemy = the OTHER side. We test both assignments and take the one giving the acting side fewer picks.
    # Simpler: treat acting side = side with FEWER picks; enemy = more picks.
    if len(blue) > len(red):
        enemy, ally = blue, red
    elif len(red) > len(blue):
        enemy, ally = red, blue
    else:
        # equal picks: pick phase alternates, assume acting=red, enemy=blue
        enemy, ally = blue, red
    cand = r['cand']
    expert = r['expert']
    if expert not in cand: continue
    es = rel_score(expert, enemy, ally)
    rs = [rel_score(c, enemy, ally) for c in cand]
    if any(x != 0 for x in rs): covered += 1
    expert_scores.append(es)
    rand_scores.append(rng.choice(rs))

expert_scores = np.array(expert_scores, dtype=float)
rand_scores = np.array(rand_scores, dtype=float)
print(f'[data] pick decisions={len(expert_scores)} with any relation={covered}')
print(f'[expert] mean rel score = {expert_scores.mean():.4f}')
print(f'[random cand] mean rel score = {rand_scores.mean():.4f}')
print(f'[diff expert-random] = {expert_scores.mean()-rand_scores.mean():+.4f}')
# paired bootstrap CI
rng = np.random.default_rng(0)
d = expert_scores - rand_scores
bs = np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(3000)])
print(f'[diff 95% CI] = [{np.quantile(bs,0.025):.4f}, {np.quantile(bs,0.975):.4f}]')
print(f'[expert positive-rate] = {(expert_scores>0).mean():.4f}  [random] = {(rand_scores>0).mean():.4f}')
