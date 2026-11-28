"""Diagnose the LLM-BP result: evaluate multiple checkpoints on the SAME test
set plus a random-LoRA baseline, and inspect answer-label distribution.

This is a sanity check for the surprising finding that the heavily-trained 3k
checkpoint scores BELOW the random baseline on the held-out tournament.
"""
import sys, json, string
from collections import Counter
sys.path.insert(0, 'scripts')

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model
import train_llm_bp_lora as T

tok = AutoTokenizer.from_pretrained(T.MODEL)
ans_ids = T.answer_token_ids(tok)
recs = [json.loads(l) for l in open(T.DATA, encoding='utf-8')]
test = [r for r in recs if r['tournament'] == '20260004'][:1500]

print('=== answer distribution ===')
print('test (20260004):', dict(sorted(Counter(r['answer'] for r in test).items())))
train = [r for r in recs if r['tournament'] != '20260004']
print('train (7 events):', dict(sorted(Counter(r['answer'] for r in train).items())))
print('uniform expectation top1=%.4f top3=%.4f' % (1/17, 3/17))

print('=== evaluate checkpoints on same 1500 test decisions ===')
def ev(model, name):
    r = T.evaluate(model, tok, test, 'cuda', ans_ids, batch_size=8)
    print('%-12s top1=%.4f top3=%.4f n=%d' % (name, r['top1'], r['top3'], r['n']), flush=True)
    del model
    torch.cuda.empty_cache()

for name, path in [('3k-2ep', 'runs/llm_bp_3k'),
                   ('smoke-200', 'runs/llm_bp_smoke'),
                   ('bs8-80', 'runs/llm_bp_bs8test')]:
    try:
        base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.bfloat16).cuda()
        m = PeftModel.from_pretrained(base, path)
        ev(m, name)
    except Exception as e:
        print(name, 'FAILED', repr(e), flush=True)

# random (untrained) LoRA baseline -- tests whether eval harness itself is biased
base = AutoModelForCausalLM.from_pretrained(T.MODEL, dtype=torch.bfloat16).cuda()
m = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
    bias='none', task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
ev(m, 'random-lora')
