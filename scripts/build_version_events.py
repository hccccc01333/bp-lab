#!/usr/bin/env python3
"""CLI: 构建英雄变动归一化事件表（append-only，可重复运行）。

用法
----
    python scripts/build_version_events.py \
        --camp-dir data/external/camp_hero_versions \
        --adjustments data/processed/tianyuan/2026-11-19/adjustments.csv \
        --details data/processed/tianyuan/2026-11-19/adjustment_details.csv \
        --out data/processed/versioning \
        --contract-version 1.0.0

输出
----
    <out>/patch_events.parquet        append-only 事件事实表
    <out>/hero_registry.parquet       英雄注册表（first_seen 隔离）
    <out>/hero_revision.parquet        确定性重建的有效区间
    <out>/build_manifest.json          data_version / provenance

重复运行：若 patch_events.parquet 已存在，只追加 content_hash 未出现过的
新事件；注册表与 revision 从全量事件确定性重建。默认值即为项目标准路径。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

# 让脚本从任意 cwd 都可以 import 项目内 ingest.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_ROOT = _REPO_ROOT / "src"
for _p in (str(_SRC_ROOT), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kplbp.versioning.ingest import (  # noqa: E402
    DEFAULT_CONTRACT_VERSION,
    build_events,
    build_manifest,
    build_registry,
    build_revisions,
    validate_outputs,
)
from kplbp.versioning.ingest import (  # noqa: E402
    load_camp,
    load_tianyuan,
    scan_independent_launch_date_sources,
    validate_camp_names_against_tianyuan,
    append_events,
    write_parquet_dates,
    QUARANTINE_DATE,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="英雄变动归一化：camp + tianyuan -> 事件表 / 注册表 / revision / manifest",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--camp-dir", default="data/external/camp_hero_versions",
                   help="camp 英雄变动 JSON 目录")
    p.add_argument("--adjustments", default="data/processed/tianyuan/2026-11-19/adjustments.csv",
                   help="tianyuan adjustments.csv")
    p.add_argument("--details", default="data/processed/tianyuan/2026-11-19/adjustment_details.csv",
                   help="tianyuan adjustment_details.csv（逐技能 old/new 明细）")
    p.add_argument("--out", default="data/processed/versioning", help="输出目录")
    p.add_argument("--contract-version", default=DEFAULT_CONTRACT_VERSION, help="契约版本")
    p.add_argument("--official-hero-dir", default="data/external/official_hero",
                   help="官方英雄 shtml 目录（复核上线日期缺口）")
    p.add_argument("--hero-update-dates", default="data/processed/91m/hero_update_dates.parquet")
    p.add_argument("--heroes-parquet", default="data/processed/heroes.parquet")
    p.add_argument("--cross-check-parquet", default="data/processed/hero_version_changes.parquet")
    p.add_argument("--games", default="data/processed/games.parquet",
                   help="派生 proxy_first_use_date 的 games 源（仅上界，不是上线日）")
    p.add_argument("--launch-dates", default="data/external/hero_launch_dates/hero_launch_dates.csv",
                   help="联网查证的上线日期 CSV（可选；缺失则全表 unknown）")
    p.add_argument("--pool-heroes", default="data/processed/heroes.parquet",
                   help="133 英雄池定义（仅筛选上线日期接入范围）")
    p.add_argument("--stats-json", default=None, help="可选：统计信息 JSON 落盘路径")
    p.add_argument("--no-append", action="store_true",
                   help="强制全量重建（默认 append-only：只追加新 content_hash）")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = Path(args.out).resolve()
    events_path = out / "patch_events.parquet"
    registry_path = out / "hero_registry.parquet"
    revisions_path = out / "hero_revision.parquet"

    # ---- 读取 ----
    camp_records, camp_stats = load_camp(args.camp_dir)
    adj, det, ty_stats = load_tianyuan(args.adjustments, args.details)
    name_check = validate_camp_names_against_tianyuan(camp_records, adj)

    # ---- 事件（append-only）----
    events, ev_stats = build_events(camp_records, adj, det)
    append_stats = {"existing_rows": 0, "appended_rows": len(events)}
    if events_path.exists() and not args.no_append:
        events, append_stats = append_events(events_path, events)
        events = events.sort_values(["effective_date", "event_id"], kind="mergesort").reset_index(drop=True)

    # ---- 派生表 ----
    pool_ids: set[int] | None = None
    pool_path = Path(args.pool_heroes)
    if pool_path.exists():
        pool_ids = set(int(x) for x in pd.read_parquet(pool_path)["hero_id"])
    registry, reg_stats = build_registry(adj, events, args.games, args.launch_dates, pool_ids)
    revisions, rev_stats = build_revisions(events)

    # ---- 写盘 ----
    write_parquet_dates(registry, registry_path, ("first_seen", "proxy_first_use_date"))
    write_parquet_dates(events, events_path, ("effective_date",))
    write_parquet_dates(revisions, revisions_path, ("valid_from", "valid_to"))

    # ---- manifest ----
    input_files: list[tuple[str, int | None]] = []
    camp_dir = Path(args.camp_dir)
    for p in sorted(camp_dir.glob("*.json")):
        input_files.append((str(p), camp_stats["records_per_file"].get(p.name, 0)))
    input_files.extend([
        (str(args.adjustments), ty_stats["adjustments_rows"]),
        (str(args.details), ty_stats["details_rows"]),
    ])
    cross = Path(args.cross_check_parquet)
    if cross.exists():
        input_files.append((str(cross), int(len(pd.read_parquet(cross)))))
    official = Path(args.official_hero_dir)
    if official.is_dir():
        for p in sorted(official.glob("*.shtml")):
            input_files.append((str(p), 0))
    for extra in (args.hero_update_dates, args.heroes_parquet, args.games):
        ep = Path(extra)
        if ep.exists():
            input_files.append((str(ep), int(len(pd.read_parquet(ep)))))
    ld = Path(args.launch_dates)
    if ld.exists():
        input_files.append((str(ld), int(len(pd.read_csv(ld)))))
    if pool_path.exists():
        input_files.append((str(pool_path), int(len(pd.read_parquet(pool_path)))))

    code_files = [Path(__file__), _REPO_ROOT / "src" / "kplbp" / "versioning" / "ingest.py"]
    launch_scan = scan_independent_launch_date_sources(
        args.official_hero_dir, args.hero_update_dates, args.heroes_parquet
    )
    usable = events[(events["date_precision"] == "day")
                    & (events["effective_date"] != QUARANTINE_DATE)]
    watermark = usable["effective_date"].max() if not usable.empty else None
    manifest = build_manifest(
        out, input_files, code_files, watermark,
        {"hero_registry": len(registry), "patch_events": len(events),
         "hero_revision": len(revisions)},
        args.contract_version,
        extra={
            "launch_date_scan": launch_scan,
            "launch_dates_ingest": reg_stats.get("launch_dates", {}),
            "append_only": append_stats,
        },
        tables={"hero_registry": registry, "patch_events": events, "hero_revision": revisions},
    )

    # ---- 自检 ----
    check = validate_outputs(
        pd.read_parquet(registry_path), pd.read_parquet(events_path), pd.read_parquet(revisions_path)
    )

    class_counts = Counter(events["change_class"]) if not events.empty else Counter()
    precision_counts = Counter(events["date_precision"]) if not events.empty else Counter()
    year_counts: Counter[str] = Counter()
    day_events = events[(events["date_precision"] == "day")
                        & (events["effective_date"] != QUARANTINE_DATE)]
    if not day_events.empty:
        year_counts = Counter(
            pd.to_datetime(day_events["effective_date"]).dt.year.astype(int).astype(str)
        )
        year_counts = Counter(dict(sorted(year_counts.items())))

    stats = {
        "camp": camp_stats,
        "tianyuan": ty_stats,
        "name_check": name_check,
        "events": ev_stats,
        "append_only": append_stats,
        "registry": reg_stats,
        "revisions": rev_stats,
        "change_class_counts": dict(class_counts),
        "date_precision_counts": dict(precision_counts),
        "year_distribution": dict(year_counts),
        "data_version": manifest["data_version"],
        "watermark": manifest["watermark"],
        "validation": check,
        "outputs": {
            "patch_events": str(events_path),
            "hero_registry": str(registry_path),
            "hero_revision": str(revisions_path),
            "build_manifest": str(out / "build_manifest.json"),
        },
    }
    if args.stats_json:
        p = Path(args.stats_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str) + "\n",
                     encoding="utf-8")

    print(json.dumps({
        "data_version": manifest["data_version"],
        "event_rows": len(events),
        "revision_rows": len(revisions),
        "quarantined": ev_stats["quarantined_total"],
        "change_class_counts": dict(class_counts),
        "year_distribution": dict(year_counts),
        "append_only": append_stats,
        "validation_ok": check["ok"],
    }, ensure_ascii=False, indent=2, default=str))
    return 0 if check["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
