"""Turn the verified v2 LLM annotations into an explicit decision-prior KB.

The relationship records carry official design intent + mechanism conditions.
They are decision knowledge in the sense of "what to consider and when", NOT
measured win-rate effects.  The output makes that epistemic status explicit.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "reports/pr1_review/deliverables/hero_relation_ai_semantic_v2.jsonl"
OUT = ROOT / "data/kb/hero_relation_decision_priors_v1.jsonl"


def main() -> None:
    rows = []
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        rows.append({
            "id": r["id"],
            "relation": r["relation"],
            "source_hero_id": r["source_hero_id"],
            "other_hero_id": r["other_hero_id"],
            "mechanism": r["mechanism"],
            "mechanism_tags": r["mechanism_tags"],
            "trigger": r["trigger"],
            "boundary": r["boundary"],
            "causal_chain": r["causal_chain"],
            "evidence_quote": r["evidence_quote"],
            "source_url": r["source_url"],
            "source_captured_at": r["captured_at"],
            "knowledge_type": "design_intent_decision_prior",
            "decision_use": "consider_mechanism_and_conditions",
            "empirical_effect_pp": None,
            "empirical_sample_n": None,
            "confidence": "design_evidence_medium_not_outcome_validated",
            "never_claim": "not_a_measured_win_rate_effect",
        })
    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                   encoding="utf-8")
    print(f"[out] {OUT} rows={len(rows)}")


if __name__ == "__main__":
    main()
