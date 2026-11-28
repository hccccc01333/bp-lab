"""Opponent desire model — no 'system' latent variable, serves BP directly.

User's directive: don't define systems (S); model observable opponent behavior;
serve the BP decision.  This script implements the cleanest such object.

QUESTION: at my decision point, among the heroes I'm choosing from (my candidate
set), which ones does the OPPONENT also want?  If predictable, I can:
  - ban a hero the opponent wants (deny), or
  - pick it first (steal).

TASK: supervised next-opponent-action prediction on MY candidate universe.
  For each decision i (my turn), find the opponent's NEXT pick or ban action.
  Restrict to the candidate set available in my row (heroes both sides can still
  act on).  Train a ranker to predict the opponent's desired hero.

VALIDATION (does opponent desire carry signal?):
  - Top-1 / Top-3 / NLL of predicting opponent's next action
  - baseline 1: uniform over candidates
  - baseline 2: meta pick/ban frequency over candidates
  - baseline 3: my own expert-action distribution (are opponent and my desires
    correlated? if the opponent just wants what I want, this is the whole story)

If a learned opponent model beats meta, opponent desire is real and can feed BP.
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def build_opponent_rows(rows, deck, action_kind):
    """Re-label my rows with the opponent's next action of the given kind.

    Returns rows with label = index in cand of opponent's next {pick|ban}, or -1.
    """
    n = len(deck["actions"])
    game_of = [f"{deck['series_ids'][i]}_{deck['game_nos'][i]}" for i in range(n)]
    gd = defaultdict(list)
    for i in range(n):
        gd[game_of[i]].append(i)
    out = []
    for r in rows:
        di = r["di"]; side = int(deck["sides"][di]); opp = 1 - side
        cand = set(r["cand"])
        nxt = None
        for j in gd[game_of[di]]:
            if j > di and int(deck["sides"][j]) == opp and deck["kinds"][j] == action_kind:
                nxt = int(deck["actions"][j]); break
        if nxt is not None and nxt in cand:
            lab = r["cand"].index(nxt)
        else:
            lab = -1
        out.append({**r, "label": lab})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--out", type=Path, default=Path("reports/opponent_desire.json"))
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
    # meta frequency from table (version-agnostic prior over candidates)
    meta_pick = np.asarray(table.meta_pick_rate, float)
    meta_ban = np.asarray(table.meta_ban_rate, float)

    report = {}
    for phase, ps in PHASES.items():
        action_kind = "pick" if phase == "pick" else "ban"
        base = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("train", "val", "test")}
        opp = {k: build_opponent_rows(base[k], data[k], action_kind) for k in ("train", "val", "test")}
        nvalid = {k: sum(1 for r in opp[k] if r["label"] >= 0) for k in ("train", "val", "test")}
        print(f"[{phase}] opp-labeled rows train/val/test = "
              f"{nvalid['train']}/{nvalid['val']}/{nvalid['test']}", flush=True)

        d_in = base["train"][0]["x"].shape[1]
        arch = "attn" if phase == "ban" else "mlp"
        # baselines: meta over candidate set, uniform
        def meta_probs(r):
            m = meta_pick if action_kind == "pick" else meta_ban
            v = np.array([m[c] for c in r["cand"]], float)
            if v.sum() <= 0: v = np.ones_like(v)
            return v / v.sum()
        def metrics(rows, probs_fn):
            h1, h3, nll = [], [], []
            for r in rows:
                if r["label"] < 0: continue
                p = probs_fn(r); lab = r["label"]
                h1.append(int(np.argmax(p) == lab))
                h3.append(int(lab in np.argsort(-p)[:3]))
                nll.append(-np.log(p[lab] + 1e-9))
            return dict(top1=float(np.mean(h1)), top3=float(np.mean(h3)), nll=float(np.mean(nll)), n=len(h1))
        baselines = {
            "uniform": metrics(opp["test"], lambda r: np.ones(len(r["cand"])) / len(r["cand"])),
            "meta": metrics(opp["test"], meta_probs),
        }
        # how often is opponent's next action == MY expert action (same hero)?
        agree = []
        n = len(data["test"]["actions"])
        gof = lambda i: f"{data['test']['series_ids'][i]}_{data['test']['game_nos'][i]}"
        gd = defaultdict(list)
        for i in range(n): gd[gof(i)].append(i)
        for r in base["test"]:
            di = r["di"]; side = int(data["test"]["sides"][di]); opp_side = 1-side
            my_expert_hero = int(r["expert"])
            nxt=None
            for j in gd[gof(di)]:
                if j>di and int(data["test"]["sides"][j])==opp_side and data["test"]["kinds"][j]==action_kind:
                    nxt=int(data["test"]["actions"][j]); break
            if nxt is not None: agree.append(int(nxt==my_expert_hero))
        baselines["my_expert_agree_rate"] = float(np.mean(agree)) if agree else 0.0

        # learned opponent model
        scores_by_seed = []
        for sd in args.seeds:
            torch.manual_seed(sd); np.random.seed(sd)
            model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
            model = fit_opp(model, opp["train"], opp["val"], args)
            sc = v27.score_rows("torch", model, opp["test"])
            scores_by_seed.append(sc)
        ens = [np.mean([s[i] for s in scores_by_seed], axis=0) for i in range(len(opp["test"]))]
        h1,h3,nll=[],[],[]
        for i,r in enumerate(opp["test"]):
            if r["label"]<0: continue
            p = softmax(ens[i]); lab=r["label"]
            h1.append(int(np.argmax(p)==lab)); h3.append(int(lab in np.argsort(-p)[:3])); nll.append(-np.log(p[lab]+1e-9))
        learned = dict(top1=float(np.mean(h1)),top3=float(np.mean(h3)),nll=float(np.mean(nll)),n=len(h1))
        report[phase] = {"n_valid": nvalid, "baselines": baselines, "learned_opponent": learned}
        print(f"[{phase}] learned t1 {learned['top1']:.4f} t3 {learned['top3']:.4f} nll {learned['nll']:.4f} "
              f"| meta t1 {baselines['meta']['top1']:.4f} t3 {baselines['meta']['top3']:.4f} nll {baselines['meta']['nll']:.4f} "
              f"| opp==my_expert {baselines['my_expert_agree_rate']:.4f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


def softmax(z):
    z = np.asarray(z, float); z -= z.max(); e = np.exp(z); return e/e.sum()


def fit_opp(model, tr, va, args):
    import copy
    x,y,pad = v27.pack(tr); vx,vy,vpad = v27.pack(va)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best=(float('inf'),None); stale=0
    for ep in range(args.epochs):
        model.train(); opt.zero_grad()
        loss = v27.listwise_loss(model(x,pad), y, pad, args.label_smooth)
        loss.backward(); opt.step()
        if ep%5==0:
            model.eval()
            with torch.no_grad(): vl=float(v27.listwise_loss(model(vx,vpad),vy,vpad,args.label_smooth))
            if vl<best[0]: best,stale=(vl,copy.deepcopy(model.state_dict())),0
            else:
                stale+=5
                if stale>=50: break
    if best[1]: model.load_state_dict(best[1])
    model.eval(); return model


if __name__ == "__main__":
    main()
