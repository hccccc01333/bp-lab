"""Smoke test for the per-hand explanation router used by the decision aid."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kplbp.env.draft import DraftState, HeroTable  # noqa: E402
from kplbp.explain import ExplanationRouter  # noqa: E402
from kplbp.paths import HEROES_PARQUET, MODELS_DIR  # noqa: E402


def main() -> None:
    heroes = [int(h) for h in json.loads(
        (MODELS_DIR / "feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]]
    table = HeroTable.from_frame(__import__("pandas").read_parquet(HEROES_PARQUET), heroes)
    router = ExplanationRouter(table)
    router.date = "2026-10-15"

    state = DraftState(hero_table=table, rules_ban_count=5, fearless=False,
                       sequence_template="kpl", bo=1)
    # play a few legal hands so both phases have visible context
    for _ in range(9):
        legal = state.legal_hero_ids()
        state.apply_hero_id(int(legal[len(legal) // 3]))

    print(f"phase={state.current_action} side={state.current_side} step={state.step}")
    seen = set()
    for hid in state.legal_hero_ids()[:40]:
        reason = router.explain(state, int(hid))
        if reason is None:
            continue
        seen.add(reason["channel"])
        assert reason["headline"] and reason["detail"], reason
        assert 0.0 <= reason["percentiles"][reason["channel"]] <= 1.0, reason
    print("channels:", sorted(seen))
    sample = router.explain(state, int(state.legal_hero_ids()[0]))
    print(json.dumps(sample, ensure_ascii=False, indent=2))

    # pick phase too
    while not state.done and state.current_action == "ban":
        state.apply_hero_id(int(state.legal_hero_ids()[0]))
    if not state.done:
        pick_reason = router.explain(state, int(state.legal_hero_ids()[0]))
        print("\n[pick phase]", json.dumps(pick_reason, ensure_ascii=False, indent=2))
    print("[ok] explanation router smoke test passed")


if __name__ == "__main__":
    main()
