"""Zero-shot probe: does KB relation knowledge in the prompt help base Qwen3?

NO training. Give the base model the standard state + candidates, and for each
candidate append a short natural-language relation to the enemy's picked heroes
(from hero_relation_decision_priors_v1.jsonl, counter/countered_by/partner).
If constrained Top-3 beats random 3/17 without any training, KB+knowledge is a
promising direction; if still random, dumping knowledge into the prompt is not
enough on its own.

Also runs a control with a NEUTRAL per-candidate sentence (same length, no
relation info) to isolate the effect of the knowledge content.
"""
import sys, json, re, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, 'scripts')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import train_llm_bp_lora_v3 as V

tok = AutoTokenizer.from_pretrained(V.MODEL)
ans_ids = V.answer_token_ids(tok)

# --- hero name <-> id maps ---------------------------------------------------
import pandas as pd
heroes = pd.read_parquet('data/processed/kpl_heroes.parquet') if False else None
# find heroes parquet via kplbp.paths
from kplbp.paths import HEROES_PARQUET
heroes = pd.read_parquet(HEROES_PARQUET)
name2id = dict(zip(heroes['hero_name'].astype(str), heroes['hero_id'].astype(int)))
id2name = {v: k for k, v in name2id.items()}

# --- KB index: (hero_id, other_id, relation) -> short knowledge ---------------
kb = [json.loads(l) for l in open('data/kb/hero_relation_decision_priors_v1.jsonl', encoding='utf-8')]
kb_index = {}
for r in kb:
    key = (int(r['source_hero_id']), int(r['other_hero_id']), r['relation'])
    mech = r.get('mechanism', '')
    trig = r.get('trigger', '')
    text = (mech + ('；' + trig if trig else ''))[:90]
    kb_index[key] = text

def rel_text(cand_id, enemy_ids):
    """Concatenate short relation knowledge between candidate and enemy heroes."""
    bits = []
    for e in enemy_ids:
        for rel in ('counters', 'countered_by', 'partner'):
            t = kb_index.get((cand_id, e, rel))
            if t:
                label = {'counters': '克制', 'countered_by': '被克制', 'partner': '配合'}[rel]
                bits.append(f"对{id2name.get(e, e)}{label}:{t}")
                break
    return '；'.join(bits[:2])

ENEMY_RE = re.compile(r'红方已Pick：([^\n。]+)')

def parse_enemy_ids(prompt):
    m = ENEMY_RE.search(prompt)
    if not m:
        return []
    names = [x.strip() for x in m.group(1).split('、') if x.strip() and x.strip() != '无']
    return [name2id[n] for n in names if n in name2id]

def build_prompt(rec, with_knowledge):
    enemy = parse_enemy_ids(rec['prompt'])
    base = rec['prompt']
    lines = [base.rstrip()]
    lines.append('参考关系（供决策）：' if with_knowledge else '备注（供决策）：')
    for i, hid in enumerate(rec['cand']):
        letter = chr(ord('A') + i)
        if with_knowledge:
            info = rel_text(int(hid), enemy)
            info = info if info else '无已录制的克制/配合关系'
        else:
            info = '该候选可用'
        lines.append(f'{letter}. {id2name.get(int(hid), hid)}：{info}')
    lines.append('只输出一个字母。')
    return '\n'.join(lines)

@torch.no_grad()
def eval_records(prompts, answers, batch_size=8):
    model = AutoModelForCausalLM.from_pretrained(V.MODEL, dtype=torch.bfloat16).cuda()
    model.eval()
    h1 = h3 = n = 0
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start+batch_size]
        golds = answers[start:start+batch_size]
        encs = [tok(p, add_special_tokens=False)['input_ids'][-767:] for p in chunk]
        maxlen = max(len(e) for e in encs)
        ids = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for i, e in enumerate(encs):
            ids[i, :len(e)] = torch.tensor(e)
            attn[i, :len(e)] = 1
        logits = model(input_ids=ids.cuda(), attention_mask=attn.cuda(),
                       use_cache=False).logits[:, -1, :].float()
        mask = torch.full_like(logits, -1e9)
        mask[:, ans_ids] = logits[:, ans_ids]
        top3 = mask.topk(3, dim=-1).indices.cpu()
        top1 = mask.argmax(dim=-1).cpu()
        for i, g in enumerate(golds):
            h1 += int(top1[i].item() == ans_ids[g])
            h3 += int(ans_ids[g] in top3[i].tolist())
            n += 1
    del model
    torch.cuda.empty_cache()
    return {'n': n, 'top1': h1/max(n,1), 'top3': h3/max(n,1)}

def main():
    from pathlib import Path
    recs = V.load_records(Path('data/processed/llm_bp_dataset.jsonl'))  # v1 plain text, smaller
    test = [r for r in recs if r['tournament'] == '20260004'][:1500]
    print(f'[data] n={len(test)} random top3={3/17:.4f}', flush=True)
    print('[sample prompt]\n' + build_prompt(test[3], True)[:900], flush=True)
    print('--- evaluating with KB knowledge ---', flush=True)
    r1 = eval_records([build_prompt(r, True) for r in test], [r['answer_idx'] for r in test])
    print('[zero-shot + KB]  ' + str(r1), flush=True)
    print('--- evaluating neutral control ---', flush=True)
    r0 = eval_records([build_prompt(r, False) for r in test], [r['answer_idx'] for r in test])
    print('[zero-shot neutral]' + str(r0), flush=True)

if __name__ == '__main__':
    main()
