"""Build compact relation matrices from the Camp App UI scrape.

Input:  ``data/processed/camp_hero_relations_ui.jsonl``
Output: ``data/processed/camp_hero_relations_ui.npz``

The matrices are scaled to unit std over non-zero entries and clipped to
[-3, 3], matching ``scripts/evaluate_camp_relation_prior.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--relations", type=Path, default=ROOT / "data/processed/camp_hero_relations_ui.jsonl")
    ap.add_argument("--heroes", type=Path, default=ROOT / "data/processed/heroes.parquet")
    ap.add_argument("--hero-ids", type=Path, default=ROOT / "data/models/feature_spec_full.json")
    ap.add_argument("--out", type=Path, default=ROOT / "data/processed/camp_hero_relations_ui.npz")
    ap.add_argument("--report", type=Path, default=ROOT / "reports/camp_hero_relations_ui_matrices.json")
    args = ap.parse_args()

    heroes = pd.read_parquet(args.heroes)
    hero_ids = sorted(int(h) for h in json.loads(args.hero_ids.read_text(encoding="utf-8"))["hero_ids"])
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, stats = load_relation_matrices(args.relations, hero_ids, name_to_id)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        counter=counter,
        duo=duo,
        trio=trio,
    )
    report = {
        "source": str(args.relations),
        "heroes": len(hero_ids),
        "stats": stats,
        "shape": list(counter.shape),
        "notes": [
            "counter is net directed: C[a,b] = index(a counters b) - index(b counters a).",
            "duo is symmetric; trio is a symmetric pair matrix from three-hero rows.",
            "Non-zero entries are scaled to unit std and clipped to [-3,3].",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[relations] wrote {args.out}")


if __name__ == "__main__":
    main()
