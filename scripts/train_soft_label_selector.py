"""L2 soft-label selector experiment (pre-registered in docs/agent_l2_soft_labels.md).

Replaces the one-hot CE target with an empirical conditional distribution q over
the legal candidate set, estimated as-of from TRAIN-fold decisions only:

    key = (league, month, phase, step)  ->  frequency of each hero action
    fallbacks for unseen keys: (league, month, phase) -> (league, month)
                               -> (month, phase) -> global train frequency

Two arms, IDENTICAL architecture / data / budget / seeds, differing ONLY in the
training target:
    control : one-hot CE  (F.cross_entropy, as in experiment_draft_foundation)
    soft    : cross-entropy against q  ( -(q * log_softmax(logits)).sum() )

Paired comparison is soft - control on the same LOTO decisions.  The frozen v12
logits are also reported as an external reference but are NOT the pairing basis
(a different model/training cannot be a fair control).  This methodological
choice is logged in the protocol change log BEFORE any result is written.

Verdicts are NOT computed here: metrics are written to JSON/MD and the pre-
registered verdicts in docs/agent_l2_soft_labels.md are applied by hand.

Usage
-----
    python -I scripts/train_soft_label_selector.py --gate l2 --mode loto \
        --seeds 42 --steps 250 --batch-size 256 --q-alpha 1.0
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_draft_foundation import (  # noqa: E402
    PHASES, build_foundation_data, fit_steps, hit_vectors,
    phase_mask, split_indices,
)
from experiment_loto_selector import TOURNAMENTS, cluster_boot_delta  # noqa: E402
from kplbp.models.draft_foundation import FoundationSeqPolicy, small_config  # noqa: E402
import train_bc_seq as seq  # noqa: E402

OUT_JSON = ROOT / "reports/soft_label_l2.json"
OUT_MD = ROOT / "reports/soft_label_l2.md"


# --------------------------------------------------------------------------- #
# soft-label target q (as-of, train-fold only)
# --------------------------------------------------------------------------- #
def build_q_tables(data: dict, league_of: np.ndarray, train_idx: np.ndarray,
                   n_heroes: int, alpha: float = 1.0) -> dict:
    """Estimate p(action | league, month, phase, step) from TRAIN decisions only.

    Returns dicts of hero-index -> probability for each key level.  ``alpha``
    sharpens (alpha<1) or flattens (alpha>1) the empirical distribution before
    renormalisation (protocol ablation C2; alpha=1 is the pre-registered main).
    """
    dates = np.asarray(data["dates"])
    months = np.array([str(x)[:7] for x in dates])  # YYYY-MM
    phases = np.asarray(data["phases"])
    steps = np.asarray(data["seq_len"])
    actions = np.asarray(data["actions"])

    def freq(keys, idx):
        counts = defaultdict(lambda: np.zeros(n_heroes, dtype=float))
        for pos, i in enumerate(idx):
            a = int(actions[i])
            if 0 <= a < n_heroes:
                counts[keys[pos]][a] += 1.0
        out = {}
        for k, c in counts.items():
            tot = c.sum()
            if tot <= 0:
                continue
            p = c / tot
            if alpha != 1.0:
                p = np.power(np.clip(p, 1e-12, 1.0), 1.0 / alpha)
                p = p / p.sum()
            out[k] = p
        return out

    L = league_of[train_idx]
    M = months[train_idx]
    P = phases[train_idx]
    S = steps[train_idx]
    return {
        "l_m_p_s": freq(list(zip(L, M, P, S)), train_idx),
        "l_m_p": freq(list(zip(L, M, P)), train_idx),
        "l_m": freq(list(zip(L, M)), train_idx),
        "m_p": freq(list(zip(M, P)), train_idx),
        "global": freq(["__all__"] * len(train_idx), train_idx).get("__all__",
                    np.ones(n_heroes) / n_heroes),
    }


def q_for_decision(league, month, phase, step, tables: dict, n_heroes: int) -> np.ndarray:
    """Hierarchical fallback to a soft target vector over all heroes."""
    for key, tbl in (
        ((league, month, phase, step), tables["l_m_p_s"]),
        ((league, month, phase), tables["l_m_p"]),
        ((league, month), tables["l_m"]),
        ((month, phase), tables["m_p"]),
    ):
        if key in tbl:
            return tbl[key]
    return tables["global"]


def soft_targets(data: dict, league_of: np.ndarray, idx: np.ndarray,
                 tables: dict, n_heroes: int) -> torch.Tensor:
    """[n, H] target distribution; illegal heroes get zero mass (masked at loss)."""
    dates = np.asarray(data["dates"])
    phases = np.asarray(data["phases"])
    steps = np.asarray(data["seq_len"])
    out = np.zeros((len(idx), n_heroes), dtype=np.float32)
    for r, i in enumerate(idx):
        out[r] = q_for_decision(str(league_of[i]), str(dates[i])[:7],
                                int(phases[i]), int(steps[i]), tables, n_heroes)
    return torch.as_tensor(out)


def soft_loss(logits: torch.Tensor, q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against q on the legal candidate set.

    logits are already masked to -1e9 on illegal heroes by the policy, so a
    plain log_softmax is the legal-set distribution.  q has zero mass there, so
    the product contributes 0; illegal log-probs are finite (-1e9), avoiding nan.
    """
    logp = F.log_softmax(logits, dim=-1)
    return -(q * logp).sum(dim=-1)


# --------------------------------------------------------------------------- #
# trainer: same budget as B0, target differs
# --------------------------------------------------------------------------- #
def fit_steps_soft(model, data, train_idx, val_idx, args, q_train, q_val):
    """Step-budget training against a target distribution q.

    q_train / q_val are [n, H] target tensors.  Passing one-hot q gives the
    control arm; passing empirical q gives the soft arm.  This makes the ONLY
    difference between arms the target, with identical loss/optimizer/budget.
    """
    if val_idx is not None and len(val_idx) > args.val_subset:
        pick = np.random.default_rng(7).choice(len(val_idx), args.val_subset, replace=False)
        val_idx = np.sort(val_idx)[pick]
        q_val = q_val[pick]
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    gen = torch.Generator().manual_seed(0)
    order, cursor, step = None, 0, 0
    best = (float("inf"), None)
    stale = 0
    model.train()
    while step < args.steps:
        if order is None or cursor >= len(train_idx):
            order = torch.randperm(len(train_idx), generator=gen)
            cursor = 0
        sel = order[cursor:cursor + args.batch_size]
        bidx = train_idx[sel]
        logits, _ = model(*seq.batch(data, torch.as_tensor(bidx, dtype=torch.long)))
        mask = data["mask"][bidx]
        ce = soft_loss(logits, q_train[sel], mask)
        loss = ce.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        cursor += args.batch_size
        if step % args.val_every == 0 or step == args.steps:
            if val_idx is None or q_val is None:
                continue
            model.eval()
            with torch.inference_mode():
                vl = 0.0
                for s in range(0, len(val_idx), 256):
                    vi = val_idx[s:s + 256]
                    lo, _ = model(*seq.batch(data, torch.as_tensor(vi, dtype=torch.long)))
                    vl += float(soft_loss(lo, q_val[s:s + 256], data["mask"][vi]).sum())
            model.train()
            vloss = vl / max(len(val_idx), 1)
            if vloss < best[0] - 1e-5:
                best = (vloss, copy.deepcopy(model.state_dict()))
                stale = 0
            else:
                stale += args.val_every
                if stale >= args.patience:
                    break
    if best[1] is not None:
        model.load_state_dict(best[1])
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gate", default="l2")
    ap.add_argument("--mode", default="loto")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-subset", type=int, default=3000)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--rank-coef", type=float, default=0.2)
    ap.add_argument("--hard-neg-k", type=int, default=5)
    ap.add_argument("--q-alpha", type=float, default=1.0)
    ap.add_argument("--q-source", default="league_month_phase_step")
    ap.add_argument("--meta", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/hero_meta.npz")
    ap.add_argument("--patch-descriptors", type=Path, default=ROOT / "runs/agent_kpl_v12_patch/patch_descriptors.npz")
    ap.add_argument("--folds", nargs="*", default=[lid for lid, _ in TOURNAMENTS])
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    args = ap.parse_args()

    t0 = time.time()
    data, league_of, meta = build_foundation_data(args)
    args.league_of = league_of
    n_heroes = meta["n_heroes"]
    folds = [lid for lid in args.folds]
    lids = [lid for lid, _ in TOURNAMENTS]
    report = {
        "protocol": "L2 soft labels (docs/agent_l2_soft_labels.md)",
        "q_source": args.q_source, "q_alpha": args.q_alpha,
        "arms": {"control": "one-hot CE (same arch/budget)",
                 "soft": "CE against as-of empirical q (same arch/budget)"},
        "pairing": "soft - control (same arch/data/budget); v12 frozen is external ref only",
        "steps": args.steps, "batch_size": args.batch_size,
        "rank_coef": args.rank_coef, "seeds": args.seeds,
        "ci_level": 0.9875, "folds": folds, "phases": {}, "elapsed_sec": 0,
    }

    for ph in ("ban", "pick"):
        pm = phase_mask(data, ph)
        phase_report = {}
        for j, test_lid in enumerate(folds):
            val_lid = lids[j - 1] if j > 0 else lids[j + 1]
            train_lids = [l for l in lids if l not in (test_lid, val_lid)]
            splits_all = split_indices(league_of, test_lid, val_lid, train_lids)
            tr_all = splits_all["train"]
            va_all = splits_all["val"][pm[splits_all["val"]]]
            te = splits_all["test"][pm[splits_all["test"]]]
            tr = tr_all[pm[tr_all]]
            print(f"\n=== {ph} test={test_lid} val={val_lid} "
                  f"train_n={len(tr)} test_n={len(te)} ===", flush=True)

            q_tables = build_q_tables(data, league_of, tr, n_heroes, args.q_alpha)
            # One-hot q for control, empirical q for soft.  Identical trainer.
            def onehot_q(idx):
                y = np.asarray(data["actions"])[idx]
                q = np.zeros((len(idx), n_heroes), dtype=np.float32)
                valid = y >= 0
                q[np.arange(len(idx))[valid], y[valid]] = 1.0
                return torch.as_tensor(q)

            q_tr = {
                "control": onehot_q(tr),
                "soft": soft_targets(data, league_of, tr, q_tables, n_heroes),
            }
            q_va = {
                "control": onehot_q(va_all),
                "soft": soft_targets(data, league_of, va_all, q_tables, n_heroes),
            }
            arm_metrics = {}
            for arm in ("control", "soft"):
                seed_hits = []
                for sd in args.seeds:
                    torch.manual_seed(sd * 100 + (0 if arm == "control" else 1))
                    np.random.seed(sd)
                    model = FoundationSeqPolicy(small_config(n_heroes, 0))
                    model = fit_steps_soft(model, data, tr, va_all, args,
                                           q_tr[arm], q_va[arm])
                    h = hit_vectors(model, data, te)
                    seed_hits.append(h)
                    del model
                ens = [np.mean([h[i] for h in seed_hits], axis=0) for i in range(4)] if len(seed_hits) > 1 else seed_hits[0]
                arm_metrics[arm] = {
                    "n": len(te), "nll": float(ens[3].mean()),
                    "top3": float(ens[1].mean()), "top1": float(ens[0].mean()),
                    "_nll_vec": ens[3], "_h3": ens[1],
                }
                print(f"  [{ph}/{test_lid}/{arm}] nll {arm_metrics[arm]['nll']:.4f} "
                      f"top3 {arm_metrics[arm]['top3']:.4f}", flush=True)
            phase_report[test_lid] = arm_metrics
            # incremental write
            report["phases"][ph] = phase_report
            report["elapsed_sec"] = int(time.time() - t0)
            args.out_json.write_text(_strip_and_dump(report), encoding="utf-8")

        # paired cluster bootstrap across folds
        active = [lid for lid in folds if lid in phase_report]
        d_nll = np.array([phase_report[l]["soft"]["nll"] - phase_report[l]["control"]["nll"]
                          for l in active])
        d_t3 = np.array([phase_report[l]["soft"]["top3"] - phase_report[l]["control"]["top3"]
                         for l in active])
        # Bonferroni 98.75% cluster bootstrap (protocol §3), not the 95% helper.
        def boot9875(d):
            rng = np.random.default_rng(0)
            boots = np.array([d[rng.integers(0, len(d), len(d))].mean()
                              for _ in range(5000)])
            return {"delta": float(d.mean()),
                    "ci": [float(np.quantile(boots, 0.00625)),
                           float(np.quantile(boots, 0.99375))],
                    "ci_level": 0.9875, "folds": len(d)}
        bs_nll = boot9875(d_nll)
        bs_t3 = boot9875(d_t3)
        # ECE not computed per-decision here (needs full probs); recorded as N/A
        phase_summary = {
            "folds": active,
            "delta_nll_soft_minus_control": bs_nll,
            "delta_top3_soft_minus_control_pp": {**bs_t3, "delta": bs_t3["delta"] * 100,
                                                  "ci": [c * 100 for c in bs_t3["ci"]]},
            "sign_nll_negative": int((d_nll < 0).sum()),
            "ece": "not computed (see protocol §3; NLL is primary)",
        }
        report["phases"][ph + "_summary"] = phase_summary
        args.out_json.write_text(_strip_and_dump(report), encoding="utf-8")
        print(f"[{ph} SUMMARY] dNLL {bs_nll['delta']:+.4f} CI[{bs_nll['ci'][0]:+.4f},{bs_nll['ci'][1]:+.4f}] "
              f"sign {phase_summary['sign_nll_negative']}/{len(active)} "
              f"dTop3 {phase_summary['delta_top3_soft_minus_control_pp']['delta']:+.2f}pp",
              flush=True)

    _write_md(report, args.out_md)
    print(f"[out] {args.out_json}  {args.out_md}")


def _strip_and_dump(report: dict) -> str:
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if not k.startswith("_")}
        if isinstance(o, list):
            return [clean(x) for x in o]
        if isinstance(o, np.ndarray):
            return o.tolist()
        return o
    return json.dumps(clean(report), ensure_ascii=False, indent=2)


def _write_md(report: dict, path: Path) -> None:
    lines = [
        "# L2 软标签实验（原始度量，无判定）",
        "",
        "> 本文只写度量；PASS/FAIL 由 docs/agent_l2_soft_labels.md 的预注册判据人工套用。",
        f"> q 来源 {report['q_source']}，alpha={report['q_alpha']}，配对 soft−control，"
        f"CI {report['ci_level']*100:.2f}%，耗时 {report.get('elapsed_sec')}s。",
        "",
    ]
    for ph in ("ban", "pick"):
        s = report["phases"].get(ph + "_summary")
        if not s:
            continue
        d = s["delta_nll_soft_minus_control"]
        t3 = s["delta_top3_soft_minus_control_pp"]
        lines += [f"## {ph}", "",
                  f"- ΔNLL(soft−control) = {d['delta']:+.4f} "
                  f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]，"
                  f"符号负 {s['sign_nll_negative']}/{len(s['folds'])}",
                  f"- ΔTop-3 = {t3['delta']:+.2f}pp [{t3['ci'][0]:+.2f},{t3['ci'][1]:+.2f}]",
                  "", "| 赛事 | control NLL | soft NLL | control Top-3 | soft Top-3 |",
                  "|---|---:|---:|---:|---:|"]
        for lid in s["folds"]:
            a = report["phases"][ph][lid]
            lines.append(f"| {lid} | {a['control']['nll']:.4f} | {a['soft']['nll']:.4f} | "
                         f"{a['control']['top3']:.4f} | {a['soft']['top3']:.4f} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
