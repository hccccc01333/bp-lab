"""A/B: does the v2 draft-value model help the deployed selector? (2026-10 holdout)

The value model (``runs/draft_value_v2_boot.npz``) is linear in hero one-hots.
For a PICK decision the marginal logit of adding hero h to our lineup is exactly
its coefficient -- no draft completion needed: unknown future picks add a
constant that is identical across candidates, so within-decision ranking is
unaffected.  This makes the cleanest possible integration test.

Arms
----
pick   deployed v29np pick head (30-dim rows) + alpha * z(coef_us[h])
ban    deployed v31raw ban head (58-dim rows)  + alpha * z(strength[h]) * pickrate[h]
       strength = average of the two side coefficients (a ban denies the hero
       to both pools; pick-rate weights how much is denied)

alpha is in SD units: selector scores are z-scored within each decision, the
value bonus is standardised across the phase's candidates.

Sweep alpha in {0, .05, .1, .2, .5}, paired bootstrap vs alpha=0, plus a
hero-shuffle control at the best alpha (a gain must come from the hero ->
coefficient assignment, not from "any extra term").

Usage
-----
    python -I scripts/evaluate_value_ab.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v31_capabilities import load_caps  # noqa: E402
import evaluate_selector_v32_phase as v32  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
ALPHAS = (0.0, 0.05, 0.1, 0.2, 0.5)


def zscore_vec(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    sd = x.std()
    return (x - x.mean()) / (sd if sd > 1e-9 else 1.0)


def load_value(path: Path):
    z = np.load(path)
    coef = np.asarray(z["coef"], dtype=float).mean(0)
    hero_ids = [int(h) for h in z["hero_ids"]]
    H = len(hero_ids)
    z1 = zscore_vec(coef[:H])           # team1 hero effect
    z2 = zscore_vec(coef[H:2 * H])      # team2 hero effect
    strength = zscore_vec((coef[:H] + coef[H:2 * H]) / 2.0)
    return hero_ids, z1, z2, strength


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--value-npz", type=Path, default=Path("runs/draft_value_v2_boot.npz"))
    ap.add_argument("--ban-ckpt", type=Path, default=Path("runs/selector_v29_ens_ban.pt"))
    ap.add_argument("--pick-ckpt", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/value_ab.json"))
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
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = load_caps(args.caps)
    v_ids, z1, z2, strength = load_value(args.value_npz)
    v_idx = {h: i for i, h in enumerate(v_ids)}
    hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}
    meta_pick = np.asarray(table.meta_pick_rate, dtype=float)
    names = {int(r.hero_id): str(r.hero_name) for r in
             __import__("pandas").read_parquet("data/processed/heroes.parquet").itertuples(index=False)}

    top = np.argsort(-strength)[:6]
    bot = np.argsort(strength)[:6]
    print("[value] strongest:", [(names.get(v_ids[i]), round(float(strength[i]), 2)) for i in top])
    print("[value] weakest:  ", [(names.get(v_ids[i]), round(float(strength[i]), 2)) for i in bot])
    mp = np.array([meta_pick[list(table.hero_ids).index(h)] if h in set(table.hero_ids) else 0.0
                   for h in v_ids])
    print(f"[value] spearman(strength, meta_pick) = {spearmanr(strength, mp).correlation:+.3f}")

    sides = np.asarray(data["test"]["sides"]).tolist()
    kinds = list(data["test"]["kinds"])
    report = {"alphas": list(ALPHAS), "phases": {}}

    for phase, ps in PHASES.items():
        rows_f = v32.build_rows(rows_all["test"], data["test"], table, ps, phase,
                                use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                use_phase=False, prior=None, phase_mode="")
        blob = torch.load(args.ban_ckpt if phase == "ban" else args.pick_ckpt,
                          map_location="cpu", weights_only=False)
        d_in = int(blob["input_dim"])
        assert d_in == rows_f[0]["x"].shape[1], \
            f"{phase}: checkpoint dim {d_in} != rows dim {rows_f[0]['x'].shape[1]}"
        scores = v32.score_v31(args.ban_ckpt if phase == "ban" else args.pick_ckpt, rows_f, phase)
        assert scores is not None

        # value bonus per (row, candidate)
        bonuses, zsels = [], []
        for r, sc in zip(rows_f, scores):
            i = r["di"]
            side = int(sides[i])
            kind = kinds[i]
            sc = np.asarray(sc, dtype=float)
            zsel = zscore_vec(sc)
            b = np.zeros(len(r["cand"]), dtype=float)
            for j, c in enumerate(r["cand"]):
                hid = hero_id_of[int(c)]
                vi = v_idx.get(hid)
                if vi is None:
                    continue
                if kind == "pick":
                    b[j] = z1[vi] if side == 0 else z2[vi]
                else:
                    b[j] = strength[vi] * meta_pick[int(c)]
            bonuses.append(b)
            zsels.append(zsel)
        if phase == "ban":
            allb = np.concatenate(bonuses)
            mu, sd = allb.mean(), allb.std() + 1e-9
            bonuses = [(b - mu) / sd for b in bonuses]

        hits = {a: ([], []) for a in ALPHAS}
        for r, zsel, b in zip(rows_f, zsels, bonuses):
            for a in ALPHAS:
                s = zsel + a * b
                order = np.argsort(-s)
                cand = r["cand"]
                ex = r["expert"]
                hits[a][0].append(int(cand[int(order[0])] == ex))
                hits[a][1].append(int(ex in [cand[int(k)] for k in order[:3]]))

        base3 = np.asarray(hits[0.0][1])
        entry = {"n_test": len(rows_f), "coverage": float(np.mean([r["label"] >= 0 for r in rows_f])),
                 "alphas": {}}
        for a in ALPHAS:
            h1 = np.asarray(hits[a][0])
            h3 = np.asarray(hits[a][1])
            e = {"top1": float(h1.mean()), "top3": float(h3.mean())}
            if a != 0.0:
                e["paired_top3_vs_a0"] = v27.paired_delta(base3, h3)
            entry["alphas"][f"{a:g}"] = e
            print(f"  [{phase}] a={a:<4g} top1 {h1.mean():.4f} top3 {h3.mean():.4f}"
                  + (f"  d3 {e['paired_top3_vs_a0']['delta']*100:+.2f}pp "
                     f"CI [{e['paired_top3_vs_a0']['ci95'][0]*100:+.2f},"
                     f"{e['paired_top3_vs_a0']['ci95'][1]*100:+.2f}]" if a else ""), flush=True)

        best_a = max((a for a in ALPHAS if a > 0),
                     key=lambda a: entry["alphas"][f"{a:g}"]["top3"])
        # hero-shuffle control at best alpha
        rng = np.random.default_rng(999)
        perm = rng.permutation(len(v_ids))
        z1s, z2s, strs = z1[perm], z2[perm], strength[perm]
        sh3 = []
        for r, zsel in zip(rows_f, zsels):
            b = np.zeros(len(r["cand"]), dtype=float)
            i = r["di"]; side = int(sides[i]); kind = kinds[i]
            for j, c in enumerate(r["cand"]):
                hid = hero_id_of[int(c)]
                vi = v_idx.get(hid)
                if vi is None:
                    continue
                if kind == "pick":
                    b[j] = z1s[vi] if side == 0 else z2s[vi]
                else:
                    b[j] = strs[vi] * meta_pick[int(c)]
            if phase == "ban":
                b = (b - mu) / sd
            s = zsel + best_a * b
            order = np.argsort(-s)
            ex = r["expert"]; cand = r["cand"]
            sh3.append(int(ex in [cand[int(k)] for k in order[:3]]))
        sh3 = np.asarray(sh3)
        entry["shuffle_control"] = {"alpha": best_a, "top3": float(sh3.mean()),
                                   "paired_vs_a0": v27.paired_delta(base3, sh3)}
        print(f"  [{phase}] shuffle@{best_a:g} top3 {sh3.mean():.4f}", flush=True)
        report["phases"][phase] = entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
