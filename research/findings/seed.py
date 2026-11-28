"""Read-only seed findings distilled from this project's prior conclusions.

These are memory aids, not new experiments.  Each entry records a negative or
boundary result with its evidence and explicit ``reopen_conditions`` so a future
agent knows exactly what would overturn it.  Seeding is idempotent.
"""

from __future__ import annotations

from typing import Any

from research.findings.store import add_finding, all_findings

SEED_FINDINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "FND-CAPABILITY-001",
        "title": (
            "Hero capability features: positive in symmetric LOTO, "
            "not stably reproduced in forward-chain validation"
        ),
        "task": "coach_prediction",
        "status": "no_stable_gain",
        "evidence": [
            "docs/selector_loto_depth.md §§2,7",
            "docs/FINAL_WRAPUP.md",
            "reports/research_conclusions_202611.md",
        ],
        "related_experiments": ["BP-A-REC-003"],
        "result": (
            "Static 133x19 capability bits gave ~+0.5pp on 2025 legacy LOTO folds but decayed "
            "to ~0 on 2026 events; the as-of-versioned v38asof re-run gave ban +0.05pp "
            "CI [-0.10,+0.18] and pick -0.02pp CI [-0.15,+0.10], both below MDE 0.22-0.26pp. "
            "The near-zero mean is version cancellation, not noise, so 'capability features "
            "are useful' is not a reproducible 2026 result."
        ),
        "scope": (
            "Hero-level capability/playstyle statistics added on top of the wide candidate "
            "pool and composition features for 2026 KPL global BP. Does not rule out a "
            "patch-aware as-of feature built from a new per-match data source."
        ),
        "reopen_conditions": (
            "Rebuild as-of versioned capability vectors from a new timestamped source and "
            "obtain a positive paired CI (low > 0) over >=8 independent series clusters, "
            "or reproduce a positive delta on games strictly after 2026-11-08."
        ),
        "tags": ["capability", "loto", "forward_chain", "as_of", "negative_result"],
    },
    {
        "id": "FND-OPE-VALUE-001",
        "title": (
            "Proxy value / OPE failed the credibility gate; "
            "trajectory IPS ESS collapsed on 165 games"
        ),
        "task": "value_estimation",
        "status": "credibility_gate_failed",
        "evidence": [
            "docs/eval_ope_conclusion.md:46-57",
            "docs/value_credibility_protocol.md",
            "reports/ope_trajectory_check.json",
        ],
        "result": (
            "Trajectory IPS ESS was 1.30/165 (ban) and 1.98/165 (pick); log weights reached "
            "~17 and one game carried 70-87% of total weight. Doubly robust needs a credible "
            "Q(s,a) that does not exist here. Proxy/value models describe co-occurrence, "
            "not causal payoff, so no win-rate improvement may be claimed."
        ),
        "scope": (
            "All win-rate, value and off-policy evaluation claims on this offline corpus "
            "with a 16-20 hand horizon and a single behaviour policy."
        ),
        "reopen_conditions": (
            "Reopen with >=10x more trajectories, per-hand immediate rewards that shorten "
            "the importance-weight product, or an independently validated calibrated value "
            "model; until then the gate stays NO-GO."
        ),
        "tags": ["value", "ope", "ess", "credibility", "negative_result"],
    },
    {
        "id": "FND-845-HISTORICAL-001",
        "title": (
            "845-hand Nov-2026 BO7 top3 35.6% is a historical selector result, "
            "not a blind test"
        ),
        "task": "coach_prediction",
        "status": "historical_result_guard",
        "evidence": [
            "docs/RESEARCH_LAB_V1.md §8",
            "docs/agent_v29_wide_pool.md",
            "docs/prereg_rag_llm_tiebreak.md",
        ],
        "related_experiments": ["BP-A-REC-006"],
        "result": (
            "The 35.6% clean-OOS Top-3 headline was obtained under the deployed selector's "
            "Top-15 union candidate pool with shared as-of pool and base logits. It is not "
            "comparable with full_legal_pool V1 baselines and must not be used as a "
            "blind-test target or leaderboard number for new models."
        ),
        "scope": (
            "Any comparison involving v29np / selector-family models on the Nov-2026 "
            "845-hand set."
        ),
        "reopen_conditions": (
            "Run a pre-registered blind test on strictly later games (>= 2026-11-09) where "
            "every arm declares candidate_policy and candidate_coverage; the 845-hand "
            "number then remains historical evidence only."
        ),
        "tags": ["845", "v29np", "candidate_pool", "historical", "blind_test"],
    },
    {
        "id": "FND-SERIES-CLUSTER-001",
        "title": (
            "Decisions inside one BO7 series are correlated: "
            "per-hand bootstrap understates uncertainty"
        ),
        "task": "evaluation_protocol",
        "status": "protocol_constraint",
        "evidence": [
            "docs/series_unit_audit.md",
            "docs/selector_loto_depth.md §1",
            "docs/group_units_prereg.md",
        ],
        "result": (
            "One BO7 contributes up to 20 hands from a single match. With only 6-8 league "
            "clusters the minimum detectable effect is 0.3-0.9pp; hand-level bootstrap can "
            "understate uncertainty for effects that small. Paired comparisons must cluster "
            "by series_id and add a sign test, with <8 clusters => insufficient_evidence."
        ),
        "scope": (
            "All paired Top-3 comparisons in this project, "
            "especially LOTO/forward with 6-8 clusters."
        ),
        "reopen_conditions": (
            "Reopen when >=30 independent series are available and series-clustered CIs agree "
            "with hand-level CIs within 0.1pp; until then keep cluster bootstrap mandatory."
        ),
        "tags": ["series", "clustering", "bootstrap", "uncertainty", "evaluation"],
    },
    {
        "id": "FND-91M-LAG-001",
        "title": "91m snapshot features need a >=2-day as-of lag",
        "task": "feature_engineering",
        "status": "leakage_guard",
        "evidence": [
            "docs/91m_data_limitations.md:37",
            "docs/bp_decision_aid.md:21-23",
            "docs/bp_research_program.md:50",
        ],
        "result": (
            "A snapshot dated d already contains d's results: test AUC was 0.808 at lag 0, "
            "0.497 at lag 1 and ~0.50-0.58 at lag >=2. Unlagged 91m-style features leak "
            "future outcomes and must never enter a benchmark task."
        ),
        "scope": (
            "Every as-of feature sourced from daily 91m / camp / selector snapshots, "
            "including meta priors and hero pick/ban rates."
        ),
        "reopen_conditions": (
            "Reopen only if a new source provides timestamped pre-match snapshots with "
            "independently verified availability; otherwise enforce the >=2-day lag in "
            "TaskSpec and the leakage audit."
        ),
        "tags": ["91m", "leakage", "as_of", "lag", "negative_result"],
    },
    {
        "id": "FND-REWORK-VALIDITY-001",
        "title": (
            "Historical BP data is contaminated by hero reworks / version drift; "
            "V1 defaults to tier_b"
        ),
        "task": "data_validity",
        "status": "protocol_constraint",
        "evidence": [
            "docs/hero_rework_filter.md",
            "research/datasets/validity.py",
            "data/processed/hero_reworks/games_valid_tier_b.parquet",
            "docs/FINAL_WRAPUP.md",
        ],
        "result": (
            "A hero reworked after a game's date makes that decision weak evidence about the "
            "current hero. Conservative tier_b filtering drops about 75% of games "
            "(9857 -> 2450), leaving 2246 train / 39 val / 165 test under the V1 splits. "
            "V1 therefore defaults to validity=rework_tier_b; unfiltered runs are sensitivity "
            "arms only, never headline results. Hero-level masking and soft down-weighting "
            "have prepared files but are not wired into the V1 runner."
        ),
        "scope": (
            "Every benchmark comparison trained on historical 2024-2026 BP games, especially "
            "claims that transfer across patches or hero reworks."
        ),
        "reopen_conditions": (
            "Reopen when hero-effective intervals are aligned to the actual tournament patch "
            "per hero (not a global rework date), or when a more reliable major-change "
            "detector restores enough clean games to run a well-powered forward test."
        ),
        "tags": ["hero_rework", "version_drift", "tier_b", "validity", "sensitivity"],
    },
)


def seed_findings() -> int:
    """Seed the six baseline findings; return the number newly inserted."""
    existing = {str(f.get("id")) for f in all_findings()}
    inserted = 0
    for finding in SEED_FINDINGS:
        if str(finding.get("id")) in existing:
            continue
        add_finding(finding)
        inserted += 1
    return inserted
