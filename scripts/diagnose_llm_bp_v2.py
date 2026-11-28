"""v2-specific diagnostics per prereg: random-lora baseline on the SAME v2
prompt, and the mandatory feature-shuffle test (permute the [..] numeric
feature blocks among candidates) to tell 'info insufficient' from 'overfit'.
"""
import sys, json, re, random
sys.path.insert(0, 'scripts')
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model
import train_llm_bp_lora as T

tok = AutoTokenizer.from_pretrained(T.MODEL)
ans_ids = T.answer_token_ids(tok)
recs = [json.loads(l) for l in open('data/processed/llm_bp_dataset_v2.jsonl', encoding='utf-8')]
test = [r for r in recs if r['tournament'] == '20260004'][:1500]


def load_trained():
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.bfloat16).cuda()
    return PeftModel.from_pretrained(base, 'runs/llm_bp_v2_10k')


def load_random():
    base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.bfloat16).cuda()
    return get_peft_model(base, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))


def ev(model, data, name):
    r = T.evaluate(model, tok, data, 'cuda', ans_ids, batch_size=8)
    print('%-18s top1=%.4f top3=%.4f n=%d' % (name, r['top1'], r['top3'], r['n']), flush=True)
    del model
    torch.cuda.empty_cache()


# 1) trained v2 (sanity check vs 0.1693)
ev(load_trained(), test, 'v2-trained')

# 2) random-lora on the identical v2 prompt -- fair "no-learning" control
ev(load_random(), test, 'v2-random-lora')

# 3) feature shuffle: permute [..] blocks among candidates within each prompt
rng = random.Random(42)
shuffled = []
for rec in test:
    p = rec['prompt']
    blocks = re.findall(r'\[[^\]]*\]', p)
    if len(blocks) >= 2:
        sh = blocks[:]
        rng.shuffle(sh)
        it = iter(sh)
        p2 = re.sub(r'\[[^\]]*\]', lambda m: next(it), p)
    else:
        p2 = p
    r2 = dict(rec)
    r2['prompt'] = p2
    shuffled.append(r2)
print('[shuffle] sample:', shuffled[0]['prompt'].split('\n')[5][:90], flush=True)
ev(load_trained(), shuffled, 'v2-feat-shuffled')
