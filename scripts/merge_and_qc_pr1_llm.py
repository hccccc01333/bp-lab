"""Merge the four LLM annotation shards and run depth/fidelity QC."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "reports/pr1_review/deliverables"
OUT = D / "hero_relation_ai_semantic_v2.jsonl"
QC = ROOT / "reports/pr1_review/llm_qc.json"


def han(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s or ""))


def main() -> None:
    records, dup = [], 0
    seen = set()
    for i in range(4):
        p = D / f"llm_shard_{i}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in seen:
                dup += 1
                continue
            seen.add(r["id"])
            records.append(r)
    records.sort(key=lambda x: x["id"])
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n",
                   encoding="utf-8")

    src = pd.read_csv(ROOT / "data/kb/hero_relations_official.csv")
    note = {f"official_{r.hero_id}_{r.relation}_{r['rank']}_{r.other_id}": str(r.note)
            for _, r in src.iterrows()}
    expected = set(note)
    missing = sorted(expected - seen)
    qc = {
        "n_records": len(records), "n_expected": len(expected),
        "n_missing": len(missing), "missing_ids": missing[:30],
        "n_duplicate": dup,
        "relation_counts": Counter(r["relation"] for r in records),
        "hero_coverage": len({r["source_hero_id"] for r in records}),
        "stat_fields_all_null": all(
            r.get("empirical_win_rate") is None and r.get("empirical_sample_n") is None
            and r.get("empirical_effect_pp") is None for r in records),
        "evidence_quote_verbatim": sum(
            r.get("evidence_quote", "") in note.get(r["id"], "") for r in records),
        "id_source_direction_ok": sum(
            r["id"].startswith(f"official_{r['source_hero_id']}_{r['relation']}_")
            and r["id"].endswith(f"_{r['other_hero_id']}") for r in records),
        "critic_flagged_locally_verified": sum("critic_note" in r for r in records),
        "depth": {
            "causal_han_min": min((han(r.get("causal_chain")) for r in records), default=0),
            "causal_han_mean": round(sum(han(r.get("causal_chain")) for r in records)
                                     / max(len(records), 1), 1),
            "trigger_han_mean": round(sum(han(r.get("trigger")) for r in records)
                                      / max(len(records), 1), 1),
            "boundary_han_mean": round(sum(han(r.get("boundary")) for r in records)
                                       / max(len(records), 1), 1),
            "sentence_min": min((r.get("causal_chain", "").count("。") for r in records),
                                default=0),
            "distinct_causal_chains": len({r.get("causal_chain") for r in records}),
        },
    }
    QC.write_text(json.dumps(qc, ensure_ascii=False, indent=2, default=str) + "\n",
                  encoding="utf-8")
    print(json.dumps(qc, ensure_ascii=False, indent=2, default=str)[:3000])
    print("[out]", OUT)


if __name__ == "__main__":
    main()
