"""Fast, auditable refresh of launch-date-derived golden columns.

Only hero release-date semantics are refreshed (legal pool, unverified flags,
data_version).  Revision maps, watermarks, splits and expert actions are copied
unchanged from the existing canonical golden parquet.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(".")
VD = ROOT / "data/processed/versioning"
GOLDEN = VD / "bp_decision_asof.parquet"
REPORT = ROOT / "reports/version_integrity/golden_launch_refresh.json"


def main() -> int:
    manifest = json.loads((VD / "build_manifest.json").read_text(encoding="utf-8"))
    dv = manifest["data_version"]
    registry = pd.read_parquet(VD / "hero_registry.parquet")
    known: dict[int, pd.Timestamp] = {}
    quarantined: set[int] = set()
    unknown: set[int] = set()
    for r in registry.itertuples(index=False):
        hid = int(r.hero_id)
        status = str(r.first_seen_status)
        if status == "known" and pd.notna(r.first_seen):
            known[hid] = pd.Timestamp(r.first_seen)
        elif status == "quarantined":
            quarantined.add(hid)
        else:
            unknown.add(hid)

    golden = pd.read_parquet(GOLDEN)
    dates = pd.to_datetime(golden["as_of_date"]).dt.normalize()
    excluded_by_day: dict[pd.Timestamp, set[int]] = {}
    for day in dates.drop_duplicates():
        excluded_by_day[day] = (
            quarantined | {h for h, d in known.items() if d > day}
        )

    legal_new = []
    degraded_ids = []
    unverified_flags = []
    n_excluded = 0
    for old_ids, day in zip(golden["legal_hero_ids"], dates):
        old_set = {int(h) for h in old_ids}
        ex = excluded_by_day[day]
        new_set = old_set - ex
        degraded = sorted(new_set & unknown)
        legal_new.append(sorted(new_set))
        degraded_ids.append(degraded)
        unverified_flags.append(bool(degraded))
        n_excluded += len(old_set - new_set)

    golden["legal_hero_ids"] = legal_new
    golden["degraded_hero_ids"] = degraded_ids
    golden["first_seen_unverified"] = unverified_flags
    golden["dataset_quality"] = "degraded"  # 16 heroes still lack independent launch dates
    golden["data_version"] = dv
    tmp = GOLDEN.with_suffix(".parquet.tmp")
    golden.to_parquet(tmp, index=False)
    tmp.replace(GOLDEN)

    report = {
        "data_version": dv,
        "rows": len(golden),
        "known_heroes": len(known),
        "unknown_heroes": len(unknown),
        "quarantined_heroes": len(quarantined),
        "total_launch_date_exclusions": n_excluded,
        "rows_with_unverified_hero": int(sum(unverified_flags)),
        "quality": "degraded",
        "note": "only launch-date-derived columns refreshed; revisions/watermarks/actions untouched",
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
