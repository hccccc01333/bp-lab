"""Intent-conditioned selector: multi-task auxiliary head (A/B against control).

Research question: does forcing the selector's encoder to predict the coach's
*intent* (weak labels from label_intents.py) improve action prediction beyond a
control trained on the identical rows/loss/architecture?

Protocol (matched to deployed v31/v29):
  ban  -> SetAttentionRanker + capability features (58-dim)
  pick -> MaskedMLP, player dims dropped (30-dim)
  train 2026-08, val 2026-09, test 2026-10 (3,300 decisions)
  ~4 seeds, paired bootstrap on test Top-3.

Two arms, identical everything except the aux head:
  control : listwise CE only
  intent  : listwise CE + lambda * intent CE (pooled state -> intent class)

At inference the intent head is DISCARDED (it is not used to pick actions) —
so this tests whether intent supervision shapes a better action representation,
not whether we can predict intent at decision time.
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
import evaluate_selector_v31_capabilities as v31  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402
from label_intents import PICK_INTENTS, BAN_INTENTS  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
INTENT_VOCAB = PICK_INTENTS + BAN_INTENTS
I2IDX = {name: i for i, name in enumerate(INTENT_VOCAB)}


class IntentRanker(torch.nn.Module):
    """Wraps the deployed ranker with an auxiliary intent-classification head."""

    def __init__(self, base: torch.nn.Module, d_model: int, n_intent: int, use_aux: bool):
        super().__init__()
        self.base = base
        self.use_aux = use_aux
        if use_aux:
            # find the first Linear's output dim in whichever trunk exists
            trunk = base.embed if hasattr(base, "embed") else base.net
            d_embed = next(m.out_features for m in trunk if isinstance(m, torch.nn.Linear))
            self.intent_head = torch.nn.Sequential(
                torch.nn.Linear(d_embed, 32), torch.nn.GELU(),
                torch.nn.Linear(32, n_intent),
            )
            self.pool_proj = torch.nn.Linear(d_embed, d_embed)

    def forward(self, x, pad=None):
        if not self.use_aux:
            return self.base(x, pad), None
        if hasattr(self.base, "embed"):  # attention ranker
            h = self.base.encoder(self.base.embed(x), src_key_padding_mask=pad)
            scores = self.base.head(h).squeeze(-1)
            mask = (~pad).unsqueeze(-1).float() if pad is not None else torch.ones_like(h[..., 0:1])
            pooled = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
        else:  # masked MLP
            scores = self.base(x, pad)
            mask = (~pad).unsqueeze(-1).float() if pad is not None else torch.ones_like(x[..., 0:1])
            ex = self.base.net[0](x)  # first linear pre-activation; approx embedding
            pooled = (ex * mask).sum(1) / mask.sum(1).clamp_min(1)
        if pad is not None:
            scores = scores.masked_fill(pad, -1e9)
        intent = self.intent_head(self.pool_proj(pooled))
        return scores, intent


def score_only(model, rows):
    """Inference: scores only, intent head ignored (matches deployed behavior)."""
    x, _y, pad = v27.pack(rows)
    with torch.no_grad():
        s, _ = model(x, pad)
    return v27.split_packed(s.numpy(), rows)


def pack_labels(rows, label_cache, split):
    """Align each row's weak intent label by its decision index (di)."""
    labs = label_cache[split]
    out = []
    for r in rows:
        di = r["di"]
        rec = labs[di] if di < len(labs) else None
        label = rec["label"] if rec else None
        out.append(I2IDX[label] if label in I2IDX else -1)
    return torch.as_tensor(out, dtype=torch.long)


def fit(model, tr_rows, va_rows, tr_int, va_int, args, use_aux):
    x, y, pad = v27.pack(tr_rows)
    vx, vy, vpad = v27.pack(va_rows)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    n = x.shape[0]; best = (float("inf"), None); stale = 0
    for epoch in range(args.epochs):
        model.train(); opt.zero_grad()
        scores, intent = model(x, pad)
        loss = v27.listwise_loss(scores, y, pad, args.label_smooth)
        if use_aux and intent is not None:
            valid = tr_int >= 0
            if valid.any():
                loss = loss + args.intent_lambda * F.cross_entropy(intent[valid], tr_int[valid])
        loss.backward(); opt.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                s, _ = model(vx, vpad)
                vl = float(v27.listwise_loss(s, vy, vpad, args.label_smooth))
            if vl < best[0]:
                best, stale = (vl, copy.deepcopy(model.state_dict())), 0
            else:
                stale += 5
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--labels-cache", type=Path, default=Path("runs/intent_labels.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--epochs", type=int, default=220)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--intent-lambda", type=float, default=0.3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=Path("reports/intent_selector.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0
    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)
    label_cache = torch.load(args.labels_cache, map_location="cpu", weights_only=False)

    report = {"intent_lambda": args.intent_lambda, "seeds": args.seeds, "phases": {}}
    for phase, ps in PHASES.items():
        rows = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("train", "val", "test")}
        # NOTE: v32.build_rows already returns the deployed dims (ban 58, pick 30).
        # Do NOT call drop_player again — pick would collapse to 10-dim.
        ints = {k: pack_labels(rows[k], label_cache, k) for k in ("train", "val", "test")}
        d_in = rows["train"][0]["x"].shape[1]
        arch = "attn" if phase == "ban" else "mlp"

        arms = {}
        for arm, use_aux in (("control", False), ("intent", True)):
            all_scores, per_seed = [], []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
                np.random.seed(sd)
                base = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                model = IntentRanker(base, d_model=48, n_intent=len(INTENT_VOCAB), use_aux=use_aux)
                model = fit(model, rows["train"], rows["val"], ints["train"], ints["val"], args, use_aux)
                sc = score_only(model, rows["test"])
                all_scores.append(sc)
                h1, h3 = v27.rank_metrics(rows["test"], sc)
                per_seed.append({"seed": sd, "top1": float(h1.mean()), "top3": float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(rows["test"]))]
            e1, e3 = v27.rank_metrics(rows["test"], ens)
            arms[arm] = {"per_seed": per_seed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()),
                         "ens_scores": [s.tolist() for s in ens]}
        # paired on Top-3 hit vectors (scores have variable length)
        ctl_h3 = v27.rank_metrics(rows["test"], [np.asarray(s) for s in arms["control"]["ens_scores"]])[1]
        int_h3 = v27.rank_metrics(rows["test"], [np.asarray(s) for s in arms["intent"]["ens_scores"]])[1]
        delta = v27.paired_delta(ctl_h3, int_h3)
        entry = {"arch": arch, "d_in": d_in, "arms": {k: {kk: vv for kk, vv in v.items() if kk != "ens_scores"}
                                                   for k, v in arms.items()},
                 "paired_intent_vs_control_top3": delta}
        report["phases"][phase] = entry
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | "
              f"intent t3 {arms['intent']['ens_top3']:.4f} | "
              f"d3 {delta['delta']*100:+.2f}pp CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
