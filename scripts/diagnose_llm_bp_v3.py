"""v3 prereg diagnostics: feature-shuffle and random-proj controls.

One model load, three sequential evals on the same 1500 test decisions:
  1) v3-trained (sanity, expect ~0.177)
  2) v3-feat-shuffled: permute each decision's feats among its candidates
  3) v3-random-proj: random-initialized feat_proj + UNTRAINED LoRA
"""
import sys, json, random
sys.path.insert(0, 'scripts')
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig, get_peft_model
import train_llm_bp_lora_v3 as V

tok = AutoTokenizer.from_pretrained(V.MODEL)
ans_ids = V.answer_token_ids(tok)
recs = V.load_records(V.DATA)
test = [r for r in recs if r['tournament'] == '20260004'][:1500]


def make_model(trained=True):
    base = AutoModelForCausalLM.from_pretrained(V.MODEL, dtype=torch.bfloat16).cuda()
    if trained:
        m = PeftModel.from_pretrained(base, 'runs/llm_bp_v3_10k')
        fp = V.build_feat_proj().cuda()
        fp.load_state_dict(torch.load('runs/llm_bp_v3_10k/feat_proj.pt', map_location='cuda'))
    else:
        m = get_peft_model(base, LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias='none', task_type='CAUSAL_LM',
            target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
        fp = V.build_feat_proj().cuda()   # random init, untrained
    trunk = m.base_model.model.model
    injector = V.FeatureInjector(fp)
    hook = trunk.embed_tokens.register_forward_hook(injector)
    return m, trunk, injector, hook


def ev(tag, data):
    m, trunk, inj, hook = make_model(trained=(tag != 'v3-random-proj'))
    r = V.evaluate(m, inj, trunk, tok, data, 'cuda', ans_ids, batch_size=8)
    print('%-20s top1=%.4f top3=%.4f n=%d' % (tag, r['top1'], r['top3'], r['n']), flush=True)
    hook.remove()
    del m
    torch.cuda.empty_cache()


# 1) sanity
ev('v3-trained', test)

# 2) feature shuffle: permute feats rows among candidates within each record
rng = random.Random(42)
shuffled = []
for rec in test:
    feats = list(rec['feats'])
    rng.shuffle(feats)
    r2 = dict(rec)
    r2['feats'] = feats
    shuffled.append(r2)
print('[shuffle] done', flush=True)
ev('v3-feat-shuffled', shuffled)

# 3) random projection + untrained LoRA
ev('v3-random-proj', test)
