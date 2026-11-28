"""v3: structured feature injection into Qwen3-0.6B for constrained BP decisions.

The 0.6B model failed v1/v2 because it cannot read numeric priors from Chinese
text. v3 bypasses text: the 44-dim selector feature vector of each candidate is
projected by a small MLP and ADDED to that candidate's letter-token embedding.
The model then uses self-attention to compare injected features, and still
outputs a single letter A..Q (constrained decoding at eval).

Memory: call the Qwen3Model trunk directly (no full [B,T,V] lm_head). A forward
hook on trunk.embed_tokens injects features; gradient checkpointing wraps layers.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

MODEL = Path("data/models/Qwen3-0.6B")
DATA = Path("data/processed/llm_bp_dataset_v3.jsonl")
LETTERS = string.ascii_uppercase[:17]  # A..Q
MAX_CAND = 25


def load_records(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def letter_positions(prompt: str, tok, ids: list[int]) -> list[int]:
    """Token index of each candidate letter (A. xxx line) within `ids`.

    Uses offset mapping: find line-start letters in the prompt text, map the
    character offset to the token that contains it.
    """
    enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    positions = []
    for m in re.finditer(r"(?m)^([A-Q])\. ", prompt):
        ch = m.start(1)
        hit = next((i for i, (s, e) in enumerate(offsets) if s <= ch < e), None)
        if hit is not None:
            positions.append(hit)
    return positions


class BPDataset(Dataset):
    def __init__(self, records, tok, max_len=768):
        self.items = []
        for r in records:
            prompt = r["prompt"]
            a_id = tok.encode(r["answer"], add_special_tokens=False)[0]
            enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            p_ids = enc["input_ids"]
            cpos = letter_positions(prompt, tok, p_ids)
            # feats padded to [MAX_CAND, 44]; cand_mask marks real candidates
            feats = np.zeros((MAX_CAND, 44), dtype=np.float32)
            fc = r["feats"]
            n = min(len(fc), MAX_CAND)
            feats[:n] = np.asarray(fc[:n], dtype=np.float32)
            cand_mask = np.zeros(MAX_CAND, dtype=np.float32)
            cand_mask[:n] = 1.0
            ids = p_ids + [a_id]
            labels = [-100] * len(p_ids) + [a_id]
            if len(ids) > max_len:
                cut = len(ids) - max_len
                ids, labels = ids[cut:], labels[cut:]
                cpos = [p - cut for p in cpos if p >= cut]
            self.items.append((ids, labels, cpos, feats, cand_mask))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    maxlen = max(len(x[0]) for x in batch)
    B = len(batch)
    input_ids = torch.full((B, maxlen), 0, dtype=torch.long)
    labels = torch.full((B, maxlen), -100, dtype=torch.long)
    attn = torch.zeros((B, maxlen), dtype=torch.long)
    cand_pos = torch.zeros((B, MAX_CAND), dtype=torch.long)
    feats = torch.zeros((B, MAX_CAND, 44), dtype=torch.float32)
    cand_mask = torch.zeros((B, MAX_CAND), dtype=torch.float32)
    for i, (ids, lab, cpos, ft, cm) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        labels[i, :n] = torch.tensor(lab)
        attn[i, :n] = 1
        k = min(len(cpos), MAX_CAND)
        cand_pos[i, :k] = torch.tensor(cpos[:k])
        feats[i] = torch.tensor(ft)
        cand_mask[i] = torch.tensor(cm)
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn,
            "cand_pos": cand_pos, "feats": feats, "cand_mask": cand_mask}


def build_feat_proj(dim=44, hidden=1024):
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, hidden),
        nn.GELU(),
        nn.Linear(hidden, hidden),
    )


class FeatureInjector:
    """forward hook on embed_tokens: add projected candidate features to letter tokens."""

    def __init__(self, proj):
        self.proj = proj
        self.feats = None
        self.cand_pos = None
        self.cand_mask = None

    def set_batch(self, feats, cand_pos, cand_mask):
        self.feats, self.cand_pos, self.cand_mask = feats, cand_pos, cand_mask

    def __call__(self, module, args, output):
        # output: [B, T, H]
        if self.feats is None:
            return output
        proj = self.proj(self.feats.float())                   # [B, C, H], proj params are fp32
        mask = self.cand_mask.float().unsqueeze(-1)            # [B, C, 1]
        proj = proj * mask
        b_idx = torch.arange(output.size(0), device=output.device).unsqueeze(1)
        pos = self.cand_pos.to(output.device).clamp(max=output.size(1) - 1)
        # only inject where cand_mask==1 (unused slots point at pos 0; masked to 0)
        output = output.clone()
        output[b_idx, pos] = output[b_idx, pos] + proj.to(output.device).to(output.dtype)
        return output


def answer_token_ids(tok):
    out = []
    for c in LETTERS:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"letter {c} tokenizes to {ids}")
        out.append(ids[0])
    return out


@torch.no_grad()
def evaluate(model, injector, trunk, tok, records, device, ans_ids, batch_size=8):
    model.eval()
    hits1 = hits3 = n = 0
    items = []
    for r in records:
        prompt = r["prompt"]
        enc = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
        p_ids = enc["input_ids"][-767:]
        cpos = [p for p in letter_positions(prompt, tok, enc["input_ids"]) if p >= len(enc["input_ids"]) - 767]
        cpos = [p - (len(enc["input_ids"]) - 767) for p in cpos]
        feats = np.zeros((MAX_CAND, 44), dtype=np.float32)
        fc = r["feats"]
        k = min(len(fc), MAX_CAND)
        feats[:k] = np.asarray(fc[:k], dtype=np.float32)
        cm = np.zeros(MAX_CAND, dtype=np.float32)
        cm[:k] = 1.0
        items.append((p_ids, cpos, feats, cm, r["answer_idx"]))

    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        maxlen = max(len(x[0]) for x in chunk)
        B = len(chunk)
        input_ids = torch.full((B, maxlen), 0, dtype=torch.long)
        attn = torch.zeros((B, maxlen), dtype=torch.long)
        cpos_t = torch.zeros((B, MAX_CAND), dtype=torch.long)
        feats_t = torch.zeros((B, MAX_CAND, 44), dtype=torch.float32)
        cm_t = torch.zeros((B, MAX_CAND), dtype=torch.float32)
        for i, (ids, cp, ft, cm, _) in enumerate(chunk):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            attn[i, :len(ids)] = 1
            k = min(len(cp), MAX_CAND)
            cpos_t[i, :k] = torch.tensor(cp[:k])
            feats_t[i] = torch.tensor(ft)
            cm_t[i] = torch.tensor(cm)
        injector.set_batch(feats_t.to(device), cpos_t.to(device), cm_t.to(device))
        hidden = trunk(input_ids=input_ids.to(device), attention_mask=attn.to(device),
                       use_cache=False).last_hidden_state
        injector.set_batch(None, None, None)
        logits = model.get_output_embeddings()(hidden[:, -1, :]).float()
        mask = torch.full_like(logits, -1e9)
        mask[:, ans_ids] = logits[:, ans_ids]
        top3 = mask.topk(3, dim=-1).indices.cpu()
        top1 = mask.argmax(dim=-1).cpu()
        for i, (_, _, _, _, gold) in enumerate(chunk):
            hits1 += int(top1[i].item() == ans_ids[gold])
            hits3 += int(ans_ids[gold] in top3[i].tolist())
            n += 1
    return {"n": n, "top1": hits1 / max(n, 1), "top3": hits3 / max(n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-tournament", default="20260004")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--eval-subset", type=int, default=1500)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("runs/llm_bp_v3"))
    ap.add_argument("--random-proj", action="store_true",
                    help="control: freeze projection + no training (random baseline)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} torch={torch.__version__}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                      task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    feat_proj = build_feat_proj().to(device)
    trunk = model.base_model.model.model  # Qwen3Model (PEFT path)
    injector = FeatureInjector(feat_proj)
    hook = trunk.embed_tokens.register_forward_hook(injector)
    trainable = [p for p in model.parameters() if p.requires_grad] + list(feat_proj.parameters())
    opt = torch.optim.AdamW(trainable, lr=args.lr)

    ans_ids = answer_token_ids(tok)
    recs = load_records(args.data)
    train_recs = [r for r in recs if r["tournament"] != args.test_tournament]
    test_recs = [r for r in recs if r["tournament"] == args.test_tournament]
    if args.max_train and len(train_recs) > args.max_train:
        train_recs = random.sample(train_recs, args.max_train)
    if args.eval_subset and len(test_recs) > args.eval_subset:
        test_recs = random.sample(test_recs, args.eval_subset)
    print(f"[data] train={len(train_recs)} test={len(test_recs)} random_proj={args.random_proj}", flush=True)

    ds = BPDataset(train_recs, tok, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)

    t0 = time.time()
    step = 0
    if not args.random_proj:
        for epoch in range(args.epochs):
            model.train()
            feat_proj.train()
            total = 0.0
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                injector.set_batch(batch["feats"], batch["cand_pos"], batch["cand_mask"])
                labels = batch["labels"]
                ans_pos = (labels != -100).float().argmax(dim=-1)
                hidden = trunk(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                               use_cache=False).last_hidden_state
                injector.set_batch(None, None, None)
                b_idx = torch.arange(labels.size(0), device=device)
                ans_hidden = hidden[b_idx, ans_pos]
                ans_logits = model.get_output_embeddings()(ans_hidden).float()
                loss = F.cross_entropy(ans_logits, labels[b_idx, ans_pos])
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()
                step += 1
            print(f"[train] epoch={epoch+1} step={step} loss={total/len(loader):.4f} "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    result = evaluate(model, injector, trunk, tok, test_recs, device, ans_ids)
    print(f"[eval] held-out {args.test_tournament}: {result}", flush=True)

    hook.remove()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    torch.save(feat_proj.state_dict(), args.out / "feat_proj.pt")
    tok.save_pretrained(args.out)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    payload = {"config": cfg, "result": result, "model": str(MODEL), "device": device}
    (args.out / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
