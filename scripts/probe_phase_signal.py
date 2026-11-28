"""Linear probe: does the 91m phase trait carry any signal for the next BP action?

The v32 selector experiment asks "can a small ranker exploit phase features".
This probe asks the cheaper, more diagnostic question: **conditional on a strong
frozen base score, do phase traits separate the expert's action from the other
candidates at all?**  If a linear listwise model cannot use them, the selector's
negative result is about the data, not about model capacity.

Layout per candidate row (built from the v27 row cache):

    [base features | role composition 6 | v31-raw score 1 | phase 8]

with the 20 player dims dropped for pick (deployed convention).  Feature sets:

    base        the frozen v31-raw score
    base+comp   base + six v28 role-composition columns
    base+comp+phase   everything
    phase_only  phase columns without the base score

Train 2026-08, select on 2026-09, report 2026-10 Top-1/Top-3 with a paired
bootstrap against the base-only probe.

Usage
-----
    python -I scripts/probe_phase_signal.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import load_caps  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
N_COMP = 6
N_PHASE = 8


class Probe(torch.nn.Module):
    """Linear listwise scorer with the same (x, pad) signature as v27 models."""

    def __init__(self, d_in: int):
        super().__init__()
        self.lin = torch.nn.Linear(d_in, 1)

    def forward(self, x, pad=None):
        s = self.lin(x).squeeze(-1)
        return s.masked_fill(pad, -1e9) if pad is not None else s


def build_split(rows_all, data, table, ps, phase, caps, prior, v31_path):
    rows = [r for r in rows_all if r["ph"] in ps]
    cap_rows = v32.build_rows(rows_all, data, table, ps, phase, use_caps=True, caps=caps,
                              use_phase=False, prior=None, phase_mode="")
    scores = v32.score_v31(v31_path, cap_rows, phase)
    rows = append_composition(rows, data, table)
    if phase == "pick":
        rows = v27.drop_player(rows, N_COMP)
    out = []
    for r, s in zip(rows, scores):
        s = np.asarray(s, dtype=np.float32)[:, None]
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(s)], dim=1)
        out.append(r)
    return v32.append_phase(out, data, table, prior, "profile")


def topk(rows, scores):
    h1, h3 = v27.rank_metrics(rows, scores)
    return float(h1.mean()), float(h3.mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pool", default="wide")
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--phase-prior", type=Path, default=Path("data/processed/91m/phase_prior.npz"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--v31-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--v31-pick", type=Path, default=Path("runs/selector_v31raw_ens_pick.pt"))
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--out", type=Path, default=Path("reports/phase_probe.json"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    args = ap.parse_args()

    data, table = v27.load_splits(args)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"][args.pool]
    prior = v32.load_phase_prior(args.phase_prior)
    caps, _ = load_caps(args.caps)
    report = {"pool": args.pool, "phases": {}}

    for phase, ps in PHASES.items():
        split = {
            k: build_split(rows_all[k], data[k], table, ps, phase, caps, prior,
                           args.v31_ban if phase == "ban" else args.v31_pick)
            for k in ("train", "val", "test")
        }
        n_cols = split["train"][0]["x"].shape[1]
        i_score = n_cols - N_PHASE - 1
        i_comp = slice(n_cols - N_PHASE - 1 - N_COMP, n_cols - N_PHASE - 1)
        i_phase = slice(n_cols - N_PHASE, n_cols)
        sets = {
            "base": [i_score],
            "base+comp": [i_comp, i_score],
            "base+comp+phase": [i_comp, i_score, i_phase],
            "phase_only": [i_phase],
        }

        def matrix(x, sel):
            parts = []
            for s in sel:
                parts.append(x[:, s] if isinstance(s, slice) else x[:, s].unsqueeze(1))
            return torch.cat(parts, dim=1)

        def pack_rows(rows, sel):
            return [{"x": matrix(r["x"], sel),
                     **{k2: r[k2] for k2 in ("label", "cand", "expert", "di", "ph")}}
                    for r in rows]

        entry = {"n_test": len(split["test"]), "sets": {}}
        base_h3 = None
        for name, sel in sets.items():
            tr = pack_rows(split["train"], sel)
            va = pack_rows(split["val"], sel)
            te = pack_rows(split["test"], sel)
            X = torch.cat([r["x"] for r in tr])
            mu, sd = X.mean(0), X.std(0) + 1e-6
            for rows in (tr, va, te):
                for r in rows:
                    r["x"] = (r["x"] - mu) / sd
            d_in = tr[0]["x"].shape[1]
            model = Probe(d_in)
            opt = torch.optim.Adam(model.parameters(), lr=0.05)
            x, y, pad = v27.pack(tr)
            for _ in range(args.epochs):
                opt.zero_grad()
                loss = v27.listwise_loss(model(x, pad), y, pad)
                loss.backward()
                opt.step()
            model.eval()
            sc_te = v27.score_rows("torch", model, te)
            h1, h3 = v27.rank_metrics(te, sc_te)
            _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
            res = {"input_dim": d_in, "val_top3": float(v3.mean()),
                   "test_top1": float(h1.mean()), "test_top3": float(h3.mean())}
            if name == "base":
                base_h3 = h3
            else:
                res["paired_vs_base"] = v27.paired_delta(base_h3, h3)
            if name == "base+comp+phase":
                w = model.lin.weight.detach().squeeze(0)
                res["phase_weights"] = [round(float(v), 3) for v in w[-N_PHASE:]]
            entry["sets"][name] = res
            print(f"  [{phase}] {name:16s} top3 {h3.mean():.4f} (val {v3.mean():.4f})", flush=True)
        report["phases"][phase] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
