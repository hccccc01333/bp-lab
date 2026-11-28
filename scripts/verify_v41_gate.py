"""Completeness check for the v41 B0/B1 gate artifacts.

Does not re-run experiments.  Verifies that the pre-registered evidence is
actually present before anyone writes a verdict into README/handoff docs.

The FAIL path is intentionally lighter than the PASS path: protocol §8 makes a
sign/CI failure irreversible, so the remaining forward folds, label-shuffle,
and 2-seed confirmation are only required when B0 passes.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B0 = ROOT / "reports/draft_foundation_b0.json"
B0MD = ROOT / "reports/draft_foundation_b0.md"
CONCLUSION = ROOT / "reports/draft_foundation_b0_conclusion.md"
B1 = ROOT / "reports/draft_foundation_b1.json"
PROTOCOL = ROOT / "docs/agent_v41_draft_foundation.md"
README = ROOT / "README.md"


def main() -> None:
    checks: list[tuple[str, bool, str]] = []

    def ck(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    for p in (B0, B0MD, CONCLUSION, B1):
        ck(f"exists:{p.name}", p.exists(), str(p))

    if not B0.exists():
        report_checks(checks)
        return
    b0 = json.loads(B0.read_text(encoding="utf-8"))
    verdict = b0.get("verdict") or {}
    failed = verdict.get("passes") is False
    ck("b0:verdict_field", bool(verdict), str(verdict.get("result", verdict))[:100])
    ck("b0:loto_folds=8", len(b0.get("folds", {})) == 8,
       f"{len(b0.get('folds', {}))}")
    # PASS needs all 6 forward folds; FAIL is already decided by sign + CI.
    need_forward = 4 if failed else 6
    ck(f"b0:forward_folds>={need_forward}",
       len(b0.get("forward", {})) >= need_forward,
       f"{len(b0.get('forward', {}))}")
    if failed:
        ck("b0:label_shuffle_not_required_on_FAIL",
           not b0.get("label_shuffle"), "FAIL stops before PASS-only control")
    else:
        ck("b0:label_shuffle_present", bool(b0.get("label_shuffle")),
           str(list(b0.get("label_shuffle", {}))))
    for k in ("loto/combined", "forward/combined"):
        st = b0.get("summary", {}).get(k, {}).get("L_minus_S", {})
        ck(f"b0:summary:{k}", bool(st),
           f"delta={st.get('delta')}, sign={st.get('sign_positive')}/{st.get('folds')}")
    ck("b0:seeds_recorded", bool(b0.get("seeds")), str(b0.get("seeds")))
    ck("b0:steps_recorded", b0.get("steps", 0) > 0, str(b0.get("steps")))

    if failed:
        txt = CONCLUSION.read_text(encoding="utf-8") if CONCLUSION.exists() else ""
        ck("conclusion:explicit_FAIL", "**B0 FAIL**" in txt or "B0 FAIL" in txt)
        ck("conclusion:line_closed", "蒸馏搜索" in txt and "关闭" in txt)
    if B1.exists():
        b1 = json.loads(B1.read_text(encoding="utf-8"))
        ck("b1:status", bool(b1.get("status")), str(b1.get("status")))
        ck("b1:rule", bool(b1.get("rule")))
        if b1.get("status") == "RUN":
            ck("b1:both_phases", set(b1.get("phases", {})) == {"ban", "pick"})
            ck("b1:has_passes", "passes" in b1, str(b1.get("passes")))
        elif b1.get("status") == "SKIPPED":
            ck("b1:skip_reason_matches_verdict",
               failed and "B0 FAIL" in str(b1.get("reason", "")))

    ck("protocol:change_log_updated",
       "实现 `scripts/experiment_draft_foundation.py`" in PROTOCOL.read_text(encoding="utf-8"))
    rt = README.read_text(encoding="utf-8")
    ck("readme:v41_status_updated",
       "B0 FAIL" in rt if failed else "v41" in rt)

    report_checks(checks)


def report_checks(checks) -> None:
    for name, ok, detail in checks:
        print(f"{'OK  ' if ok else 'MISS'} {name:36s} {detail}")
    n_ok = sum(ok for _, ok, _ in checks)
    print(f"\n{n_ok}/{len(checks)} checks passed")
    raise SystemExit(0 if n_ok == len(checks) else 1)


if __name__ == "__main__":
    main()
