"""V5 F3 prototype: intent-aware multi-task learning with a TRAINABLE shared layer.

PRE-REGISTERED in docs/prereg_research_lab_v5.md (F3).  HONEST SCOPE: DEVELOPMENT
SET on the reviewed 11-01 series (NOT independent blind test).  Intent labels are
rule-derived from the coach's own text (intent_labels.py), NOT LLM-generated.

Architecture (fixed after discovering that independent heads cannot transfer):
    h = tanh(ctx @ V)                <- SHARED, trainable (this is the point)
    BP logits    = z_A05 + h @ W_bp  <- main task
    intent logits= h @ W_int         <- auxiliary task
    L = L_BP + alpha * L_intent
  - L_intent only on rows with a non-plain intent label (64 of 86); plain/unlabeled
    rows contribute L_BP only -- exactly prereg F3.
  - alpha=0 disables the auxiliary task -> single-task baseline.
  - The intent gradient flows through V (shared), so alpha genuinely affects BP.

Shared representation starts from frozen A05 draft_context (40d); V is a small
trainable map (40->16).  This is a PROTOTYPE of the multi-task idea, not a full
A05 weight update -- 86 labels cannot identify a large model.

LOGO-CV by game: compare alpha in {0, 0.25, 0.5, 1.0} on held-out game.
Metrics: BP Top-1/Top-3/MRR + intent accuracy on labeled rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from research.methods.base import draft_context
from research.v5.frozen_a05 import FrozenA05
from research.v5.intent_labels import LABELS, load_labeled
from research.v5.rebuild_expert_series import rebuild

REPORT = Path("reports/v5_f3_dev.md")
RNG = np.random.default_rng(42)
H_DIM = 16


def build_data():
    tasks = rebuild()
    lab_by_step = {(c["game"], c["step"]): c for c in load_labeled()}
    a05 = FrozenA05()
    rows = []
    for t in tasks:
        c = lab_by_step.get((int(t.game_index), int(t.hand_index)))
        rows.append({
            "game": int(t.game_index), "step": int(t.hand_index),
            "label": int(t.expert_index), "mask": np.asarray(t.legal_mask, dtype=bool),
            "z": a05.raw_logits(t),
            "ctx": np.asarray(draft_context(t), dtype=np.float64),
            "intent": c["intent_type"] if c else None,
        })
    return rows


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def init_params(d, n_bp, n_int, rng):
    V = rng.normal(0, 0.05, (d, H_DIM))
    Wbp = rng.normal(0, 0.01, (H_DIM, n_bp))
    Wint = rng.normal(0, 0.05, (H_DIM, n_int))
    return V, Wbp, Wint


def train(train_rows, alpha, n_int, seed=0, epochs=250, lr=0.05, C=1e-4):
    rng = np.random.default_rng(seed)
    d = train_rows[0]["ctx"].shape[0]
    n_bp = len(train_rows[0]["z"])
    V, Wbp, Wint = init_params(d, n_bp, n_int, rng)
    for _ in range(epochs):
        gV = np.zeros_like(V); gWbp = np.zeros_like(Wbp); gWint = np.zeros_like(Wint)
        for r in train_rows:
            x = r["ctx"]
            h = np.tanh(x @ V)
            # BP task over legal heroes
            legal = np.where(r["mask"])[0]
            logits = r["z"][legal] + (h @ Wbp)[legal]
            p = softmax(logits)
            lab_pos = int(np.where(legal == r["label"])[0][0])
            p[lab_pos] -= 1.0
            gWbp[:, legal] += np.outer(h, p)
            gV += np.outer(x, (Wbp[:, legal] @ p) * (1 - h**2))
            # Intent task (labeled non-plain only)
            if r["intent"] is not None:
                y = LABELS.index(r["intent"])
                ilog = h @ Wint
                ip = softmax(ilog)
                ip[y] -= 1.0
                gWint += alpha * np.outer(h, ip)
                gV += alpha * np.outer(x, (Wint @ ip) * (1 - h**2))
        n = len(train_rows)
        V -= lr * (gV / n + C * V)
        Wbp -= lr * (gWbp / n + C * Wbp)
        Wint -= lr * (gWint / n + C * Wint)
    return V, Wbp, Wint


def eval_bp(rows, V, Wbp):
    t1 = t3 = 0; rr = []
    for r in rows:
        h = np.tanh(r["ctx"] @ V)
        logits = np.where(r["mask"], r["z"] + (h @ Wbp), -np.inf)
        order = [int(i) for i in np.argsort(-logits) if r["mask"][i]]
        t1 += int(order[0] == r["label"])
        t3 += int(r["label"] in order[:3])
        rr.append(1.0 / (order.index(r["label"]) + 1))
    return t1 / len(rows), t3 / len(rows), float(np.mean(rr))


def eval_intent(rows, V, Wint):
    lab = [r for r in rows if r["intent"] is not None]
    if not lab:
        return None
    correct = sum(int(LABELS.index(r["intent"]) == int(np.argmax(np.tanh(r["ctx"] @ V) @ Wint))) for r in lab)
    return correct / len(lab)


def main():
    rows = build_data()
    games = sorted(set(r["game"] for r in rows))
    n_int = len(LABELS)
    print("rows", len(rows), "intent-labeled", sum(1 for r in rows if r["intent"]))
    print("E00 baseline (from F1): top1=0.225 top3=0.433")

    summary = {}
    for alpha in (0.0, 0.25, 0.5, 1.0):
        t1s, t3s, mrrs = [], [], []
        for held in games:
            tr = [r for r in rows if r["game"] != held]
            te = [r for r in rows if r["game"] == held]
            V, Wbp, Wint = train(tr, alpha, n_int, seed=held)
            a, b, c = eval_bp(te, V, Wbp)
            t1s.append(a); t3s.append(b); mrrs.append(c)
        summary[alpha] = (float(np.mean(t1s)), float(np.mean(t3s)), float(np.mean(mrrs)))
        print(f"alpha={alpha}: BP top1={np.mean(t1s):.3f} top3={np.mean(t3s):.3f} mrr={np.mean(mrrs):.3f}")

    # intent accuracy sanity (LOGO, labeled only)
    accs = []
    for held in games:
        tr = [r for r in rows if r["game"] != held and r["intent"]]
        te = [r for r in rows if r["game"] == held and r["intent"]]
        if not te:
            continue
        V, Wbp, Wint = train(tr, 1.0, n_int, seed=held)
        a = eval_intent(te, V, Wint)
        if a is not None:
            accs.append(a)
    print("intent acc (LOGO labeled):", round(float(np.mean(accs)), 3) if accs else "n/a")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "scope": "DEVELOPMENT-SET exploration; NOT independent blind test",
        "n_rows": len(rows), "n_intent_labeled": sum(1 for r in rows if r["intent"]),
        "shared_repr": "frozen A05 draft_context(40d) -> trainable tanh(40->16) shared layer V",
        "labeling": "rule-based from coach text, no LLM",
        "results": {str(a): {"top1": v[0], "top3": v[1], "mrr": v[2]} for a, v in summary.items()},
        "intent_acc_logo": float(np.mean(accs)) if accs else None,
        "verdict": "see report; no_gain if multi-task <= single-task",
        "caveats": ["86 labels, 64 intent - underpowered", "prototype shared layer, not full A05 weight update",
                    "single series, LOGO by game", "intent labels are rule-derived weak supervision"],
    }
    REPORT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", REPORT)


if __name__ == "__main__":
    main()
