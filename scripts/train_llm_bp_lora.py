"""LoRA fine-tune Qwen3-0.6B for constrained-candidate BP decisions.

Task (user-approved 2026-11-19, "restricted candidate decision"):
  * input  = Chinese text of the draft state + lettered candidate list (A..Q)
  * output = a single letter token pointing at the chosen hero
  * loss   = cross-entropy on the answer letter token ONLY (prompt masked)

This is the v41 LLM route.  Candidate pool and tournament split are IDENTICAL to
the deployed selector (LOTO wide pool, runs/selector_loto_rows.pt), so Top-1/Top-3
can be compared pairwise against selector v29.

Hardware: GTX 1650 4GB, installed in the isolated .venv_llm with CUDA torch.
Model fits in ~1.5GB (bf16) + LoRA + activations.

Usage:
    .venv_llm/Scripts/python.exe scripts/train_llm_bp_lora.py \
        --test-tournament 20260004 --epochs 2 --out runs/llm_bp_test
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MODEL = Path("data/models/Qwen3-0.6B")
DATA = Path("data/processed/llm_bp_dataset.jsonl")
LETTERS = string.ascii_uppercase[:17]  # A..Q
LOTO_TOURNAMENTS = [
    "20250001", "20250002", "20250003", "20250004",
    "20260001", "20260002", "20260003", "20260004",
]


def load_records(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8")]


class BPDataset(Dataset):
    """Tokenize prompt + answer; mask everything except the answer letter."""

    def __init__(self, records: list[dict], tok, max_len: int = 768):
        self.items = []
        for r in records:
            prompt = r["prompt"]
            answer = r["answer"]
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            a_ids = tok(answer, add_special_tokens=False)["input_ids"]
            if len(a_ids) != 1:
                # Qwen BPE may split a letter with a leading space; use the plain letter id
                a_ids = [tok.encode(answer, add_special_tokens=False)[0]]
            ids = p_ids + a_ids
            labels = [-100] * len(p_ids) + [a_ids[0]]
            if len(ids) > max_len:
                ids, labels = ids[-max_len:], labels[-max_len:]
            self.items.append((ids, labels))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(batch):
    maxlen = max(len(x[0]) for x in batch)
    input_ids = torch.full((len(batch), maxlen), 0, dtype=torch.long)
    labels = torch.full((len(batch), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), maxlen), dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids)
        labels[i, :n] = torch.tensor(lab)
        attn[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}


def answer_token_ids(tok) -> list[int]:
    """Token ids for A..Q with no leading space."""
    out = []
    for c in LETTERS:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) != 1:
            raise SystemExit(f"letter {c} tokenizes to {ids}, need single token")
        out.append(ids[0])
    return out


@torch.no_grad()
def evaluate(model, tok, tok_records: list[dict], device, ans_ids, batch_size=16) -> dict:
    """Constrained eval: mask logits to A..Q at the answer position, report Top-1/Top-3."""
    model.eval()
    hits1 = hits3 = 0
    n = 0
    # Build inputs ending right after the prompt; predict the next token = answer.
    items = []
    for r in tok_records:
        p_ids = tok(r["prompt"], add_special_tokens=False)["input_ids"][-767:]
        items.append((p_ids, r["answer_idx"]))

    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        maxlen = max(len(x[0]) for x in chunk)
        input_ids = torch.full((len(chunk), maxlen), 0, dtype=torch.long)
        attn = torch.zeros((len(chunk), maxlen), dtype=torch.long)
        for i, (ids, _) in enumerate(chunk):
            input_ids[i, :len(ids)] = torch.tensor(ids)
            attn[i, :len(ids)] = 1
        trunk = model.base_model.model.model  # Qwen3Model
        hidden = trunk(input_ids=input_ids.to(device), attention_mask=attn.to(device),
                       use_cache=False).last_hidden_state
        logits = model.get_output_embeddings()(hidden[:, -1, :]).float()  # [B, V]
        mask = torch.full_like(logits, -1e9)
        mask[:, ans_ids] = logits[:, ans_ids]
        top3 = mask.topk(3, dim=-1).indices.cpu()
        top1 = mask.argmax(dim=-1).cpu()
        for i, (_, gold) in enumerate(chunk):
            hits1 += int(top1[i].item() == ans_ids[gold])
            hits3 += int(ans_ids[gold] in top3[i].tolist())
            n += 1
    return {"n": n, "top1": hits1 / max(n, 1), "top3": hits3 / max(n, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-tournament", default="20260004",
                    help="held-out LOTO tournament; train on the other 7")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--data", type=Path, default=DATA,
                    help="dataset jsonl (v2 uses --data data/processed/llm_bp_dataset_v2.jsonl)")
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--eval-subset", type=int, default=1500,
                    help="cap eval records for speed (0 = all)")
    ap.add_argument("--max-train", type=int, default=0,
                    help="cap train records for smoke tests (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("runs/llm_bp_loto"))
    ap.add_argument("--label-shuffle", action="store_true",
                    help="control: randomly permute answer letters")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[env] device={device} torch={torch.__version__}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device)
    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora)
    # gradient checkpointing: trade compute for memory on 4GB VRAM
    model.gradient_checkpointing_enable()
    model.print_trainable_parameters()

    ans_ids = answer_token_ids(tok)
    print(f"[tokens] answer ids {list(zip(LETTERS[:5], ans_ids[:5]))}", flush=True)

    recs = load_records(args.data)
    train_recs = [r for r in recs if r["tournament"] != args.test_tournament]
    test_recs = [r for r in recs if r["tournament"] == args.test_tournament]
    if args.max_train and len(train_recs) > args.max_train:
        train_recs = random.sample(train_recs, args.max_train)
    if args.eval_subset and len(test_recs) > args.eval_subset:
        test_recs = random.sample(test_recs, args.eval_subset)

    if args.label_shuffle:
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(train_recs))
        shuffled = [dict(r) for r in train_recs]
        letters_pool = [r["answer"] for r in train_recs]
        for i, j in enumerate(perm):
            shuffled[i]["answer"] = letters_pool[j]
            shuffled[i]["answer_idx"] = LETTERS.index(letters_pool[j])
        train_recs = shuffled

    print(f"[data] train={len(train_recs)} test={len(test_recs)} "
          f"test_tournament={args.test_tournament}", flush=True)

    train_ds = BPDataset(train_recs, tok, args.max_len)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=0)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    t0 = time.time()
    step = 0
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            # Memory-efficient: call the transformer trunk directly to avoid the
            # full-sequence lm_head (Qwen3ForCausalLM.forward always materializes
            # [B,T,V] logits, which OOMs on 4GB).  Then score ONLY answer positions.
            labels = batch["labels"]
            ans_pos = (labels != -100).float().argmax(dim=-1)  # [B]
            trunk = model.base_model.model.model  # Qwen3Model
            hidden = trunk(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"],
                           use_cache=False).last_hidden_state  # [B, T, d]
            b_idx = torch.arange(labels.size(0), device=device)
            ans_hidden = hidden[b_idx, ans_pos]  # [B, d]
            ans_logits = model.get_output_embeddings()(ans_hidden).float()  # [B, V]
            ans_label = labels[b_idx, ans_pos]
            loss = F.cross_entropy(ans_logits, ans_label)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item()
            step += 1
        print(f"[train] epoch={epoch+1} step={step} loss={total_loss/len(loader):.4f} "
              f"elapsed={time.time()-t0:.0f}s", flush=True)

    result = evaluate(model, tok, test_recs, device, ans_ids)
    print(f"[eval] held-out {args.test_tournament}: {result}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    payload = {
        "config": cfg, "result": result,
        "model": str(MODEL), "device": device,
        "answer_ids": {c: i for c, i in zip(LETTERS, ans_ids)},
    }
    (args.out / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[done] saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
