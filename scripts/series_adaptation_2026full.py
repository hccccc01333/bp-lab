"""Whole-2026 ban adaptation validation (larger sample, narrower CI).

Uses the deployed selector on all 1476 games / 352 series of 2026, comparing
ban Top-3 in early games (1-2) vs late games (4+) within the same series, with
series-level bootstrap. This tests whether the ban-adaptation signal seen on
Oct (41 series) is real with ~6x more series.

Requires runs/selector_cache_2026full.pt (built by evaluate_selector_v25 with
test=2026-01-01..2026-11-01).
"""
from __future__ import annotations
import os
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_cache_2026full.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/series_adaptation_2026full.json"))
    args = ap.parse_args()

    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-01-01", "2026-06-01"
    a.val_start, a.val_end = "2026-06-01", "2026-07-01"
    a.test_start, a.test_end = "2026-01-01", "2026-11-01"
    a.label_smooth = 0.0
    a.sample_min_hits = 2
    data, table = v27.load_splits(a)
    deck = data["test"]
    print(f"[data] test decisions={len(deck['actions'])} series={len(set(str(x) for x in deck['series_ids']))}", flush=True)

    # build wide rows from cache
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    camp_ban, camp_pick = v27.camp_vectors(a, table)
    rows_all = v27.build_rows_for_pool("wide", {"test": deck}, table, cache, camp_ban, camp_pick, a)
    wide = rows_all["test"]
    print(f"[rows] wide rows={len(wide)}", flush=True)

    caps, _ = v31.load_caps(args.caps)
    report = {"n_decisions": len(deck['actions']), "n_series": len(set(str(x) for x in deck['series_ids'])), "phases": {}}
    for phase, ps in PHASES.items():
        rows = v32.build_rows(wide, deck, table, ps, phase,
                              use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                              use_phase=False, prior=None, phase_mode="")
        ckpt = Path("runs/selector_v29_ens_ban.pt") if phase == "ban" else Path("runs/selector_v29np_ens_pick.pt")
        scores = v32.score_v31(ckpt, rows, phase)
        if scores is None:
            print(f"[{phase}] no checkpoint", flush=True); continue
        h1, h3 = v27.rank_metrics(rows, scores)
        ser = [str(deck["series_ids"][r["di"]]) for r in rows]
        gno = [int(deck["game_nos"][r["di"]]) for r in rows]

        # Top-3 by game_no with series-level CI
        by_game = {}
        for g in sorted(set(gno)):
            m = np.array([x == g for x in gno])
            if m.sum() < 20: continue
            bg = defaultdict(list)
            for s, h in zip(np.array(ser)[m], h3[m]): bg[s].append(h)
            rng = np.random.default_rng(0); ss = sorted(bg); boots = []
            for _ in range(3000):
                idx = rng.integers(0, len(ss), len(ss))
                boots.append(np.concatenate([bg[ss[i]] for i in idx]).mean())
            by_game[str(g)] = {"n_hands": int(m.sum()), "n_series": len(bg),
                               "top3": float(h3[m].mean()),
                               "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))]}

        # within-series early (<=2) vs late (>=4), compare per-series means
        be, bl = defaultdict(list), defaultdict(list)
        for s, g, h in zip(ser, gno, h3):
            if g <= 2: be[s].append(h)
            if g >= 4: bl[s].append(h)
        common = sorted(set(be) & set(bl))
        em = np.array([np.mean(be[s]) for s in common])
        lm = np.array([np.mean(bl[s]) for s in common])
        dvec = lm - em
        rng = np.random.default_rng(0)
        boots = np.array([dvec[rng.integers(0, len(dvec), len(dvec))].mean() for _ in range(5000)])
        delta = {"delta": float(dvec.mean()),
                 "ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))],
                 "n_series": len(common), "p_two_sided": float(2 * min((dvec <= 0).mean(), (dvec >= 0).mean()))}

        report["phases"][phase] = {"by_game_no": by_game, "early_vs_late": delta}
        print(f"\n[{phase}] Top-3 by game_no:", flush=True)
        for g, v in by_game.items():
            print(f"  game {g}: {v['top3']:.3f} CI[{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}] "
                  f"(n={v['n_hands']}, {v['n_series']} series)", flush=True)
        print(f"  late-early (within series, n={len(common)}): {delta['delta']*100:+.2f}pp "
              f"CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}]", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
