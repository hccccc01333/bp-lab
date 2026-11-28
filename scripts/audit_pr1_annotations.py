"""Audit PR #1 knowledge-base deliverables (downloaded into .tmp_pr1 worktree).

Checks: fidelity to source CSV, direction encoding, mechanism-label diversity,
hero-ID alignment with the project's hero tables, and empirical agreement with
the project's counter/duo matrices.  Read-only; writes a review JSON.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PR = ROOT / "reports/pr1_review/deliverables"
OUT = ROOT / "reports/pr1_review"
OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ann = [json.loads(l) for l in (PR / "hero_relation_ai_annotations_v1.jsonl").open(encoding="utf-8")]
    cards = [json.loads(l) for l in (PR / "hero_coach_cards_v1.jsonl").open(encoding="utf-8")]
    src = pd.read_csv(ROOT / "data/kb/hero_relations_official.csv")
    res: dict = {"n_ann": len(ann), "n_cards": len(cards), "n_source_rows": len(src)}

    # 1. relation / direction fidelity
    res["relation_counts"] = Counter(a["relation"] for a in ann)
    bad_dir = 0
    for a in ann:
        if a["relation"] == "counters":
            ok = a["attacker"] == a["source_hero"]["name"] and a["defender"] == a["other_hero"]["name"]
        elif a["relation"] == "countered_by":
            ok = a["attacker"] == a["other_hero"]["name"] and a["defender"] == a["source_hero"]["name"]
        else:
            ok = a["attacker"] is None and a["defender"] is None
        bad_dir += int(not ok)
    res["direction_errors"] = bad_dir

    # 2. source anchoring: every id / note / url must exist in source CSV
    src_key = {(int(r.hero_id), str(r.relation), int(r.other_id)): str(r.note)
               for r in src.itertuples(index=False)}
    src_url = {(int(r.hero_id), str(r.relation), int(r.other_id)): str(r.source_url)
               for r in src.itertuples(index=False)}
    unmatched, note_mismatch, url_mismatch = [], 0, 0
    for a in ann:
        k = (int(a["source_hero"]["id"]), a["relation"], int(a["other_hero"]["id"]))
        if k not in src_key:
            unmatched.append(a["id"])
            continue
        note_mismatch += int(a["official_reason"] != src_key[k])
        url_mismatch += int(a["official_source_url"] != src_url[k])
    res.update({"unmatched_rows": len(unmatched), "note_mismatch": note_mismatch,
                "url_mismatch": url_mismatch})

    # 3. mechanism label diversity and annotation method
    res["annotation_methods"] = Counter(a["annotation_method"] for a in ann)
    res["primary_mechanisms"] = Counter(a["primary_mechanism"] for a in ann).most_common(20)
    res["n_distinct_primary_mechanism"] = len({a["primary_mechanism"] for a in ann})
    res["n_distinct_comment"] = len({a["coach_comment"] for a in ann})
    res["stat_fields_all_null"] = all(
        a["statistical_matchup_win_rate"] is None and a["statistical_combo_win_rate"] is None
        and a["statistical_sample_n"] is None and a["estimated_effect_pp"] is None
        for a in ann)

    # 4. hero-ID alignment
    heroes = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
    hid_cap = set(int(x) for x in heroes["hero_id"]) if "hero_id" in heroes.columns else set()
    hdf = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    hid_model = set(int(x) for x in hdf["hero_id"])
    ann_ids = set(int(a["source_hero"]["id"]) for a in ann)
    res["hero_alignment"] = {
        "ann_heroes": len(ann_ids), "capability_csv_heroes": len(hid_cap),
        "model_heroes": len(hid_model),
        "ann_in_model": len(ann_ids & hid_model),
        "ann_not_in_model": sorted(ann_ids - hid_model),
        "model_without_ann": sorted(hid_model - ann_ids),
    }

    # 5. empirical agreement: official counters vs local counter matrix
    z = np.load(ROOT / "data/processed/camp_hero_relations_ui.npz", allow_pickle=True)
    zids = {int(h): i for i, h in enumerate(z["hero_ids"])}
    ctr = np.asarray(z["counter"], dtype=float)
    duo = np.asarray(z["duo"], dtype=float)
    pairs = []
    for a in ann:
        if a["relation"] != "counters":
            continue
        u, v = int(a["source_hero"]["id"]), int(a["other_hero"]["id"])
        if u in zids and v in zids:
            pairs.append((ctr[zids[u], zids[v]], "counter"))
        # countered_by: other -> source
        u, v = int(a["other_hero"]["id"]), int(a["source_hero"]["id"])
        if u in zids and v in zids:
            pairs.append((ctr[zids[u], zids[v]], "countered_by"))
    # partner rows
    for a in ann:
        if a["relation"] != "partner":
            continue
        u, v = int(a["source_hero"]["id"]), int(a["other_hero"]["id"])
        if u in zids and v in zids:
            pairs.append((duo[zids[u], zids[v]], "partner"))
    by = {}
    for kind in ("counter", "countered_by", "partner"):
        vals = np.array([x for x, k in pairs if k == kind])
        by[kind] = {"n": len(vals), "mean": float(vals.mean()) if len(vals) else None,
                    "zero_frac": float((vals == 0).mean()) if len(vals) else None}
    res["empirical_agreement"] = by

    # baseline: all directed pairs among the local relation-table heroes
    ids = [int(h) for h in z["hero_ids"]]
    idx = [zids[i] for i in ids if i in zids]
    off = np.array([ctr[np.ix_(idx, idx)][i, j]
                    for i in range(len(idx)) for j in range(len(idx)) if i != j])
    offd = np.array([duo[np.ix_(idx, idx)][i, j]
                     for i in range(len(idx)) for j in range(len(idx)) if i != j])
    rng = np.random.default_rng(0)
    perm = [float(off[rng.integers(0, len(off), 230)].mean()) for _ in range(2000)]
    permd = [float(offd[rng.integers(0, len(offd), 230)].mean()) for _ in range(2000)]
    res["baseline"] = {
        "counter_all_pairs_mean": float(off.mean()),
        "counter_random230_mean_p2.5": float(np.percentile(perm, 2.5)),
        "counter_random230_mean_p97.5": float(np.percentile(perm, 97.5)),
        "duo_all_pairs_mean": float(offd.mean()),
        "duo_random230_mean_p2.5": float(np.percentile(permd, 2.5)),
        "duo_random230_mean_p97.5": float(np.percentile(permd, 97.5)),
        "counter_official_vs_random": "above" if by["counter"]["mean"] > np.percentile(perm, 97.5) else "inside",
        "duo_official_vs_random": "above" if by["partner"]["mean"] > np.percentile(permd, 97.5) else "inside",
    }

    (OUT / "audit.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str) + "\n",
                                    encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("primary_mechanisms", "hero_alignment")},
                     ensure_ascii=False, indent=2, default=str)[:4000])
    print("hero_alignment:", json.dumps(res["hero_alignment"], ensure_ascii=False))
    print("[out]", OUT / "audit.json")


if __name__ == "__main__":
    main()
