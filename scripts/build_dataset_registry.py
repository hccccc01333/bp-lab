"""Build a machine-readable + human-readable dataset registry.

Run after any dataset rebuild:  python scripts/build_dataset_registry.py
The registry records file hashes so accidental cross-experiment dataset swaps
are detectable.  Each research line declares its own canonical dataset and
split protocol; mixing across lines is explicitly forbidden.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path("data")
OUT = Path("research/datasets")

# (id, path, research_line, unit, split_protocol, validity, generator, allowed, forbidden)
DEFS = [
    (
        "kpl_games_v1", "data/processed/games.parquet", "game_level_bc_outcome",
        "game", "bc: <2026-01-01 train / 2026 holdout test; outcome: <2026-01-01 train / 01-01..04-25 calib / >=04-25 test",
        "unfiltered baseline", "scripts/build_dataset.py",
        "BC imitation + outcome baseline (our 8-arm experiments)",
        "Do not compare its metrics with Research Lab V1 (different split/pool)",
    ),
    (
        "rework_tier_b", "data/processed/hero_reworks/games_valid_tier_b.parquet", "game_level_bc_outcome;research_lab_v1",
        "game", "inherits kpl_games_v1 (BC) OR bp_dataset_v1/forward_v1 (Lab V1)",
        "strict hero-level rework filter (90 events / 69 heroes)",
        "scripts/analyze_hero_reworks.py",
        "BC/outcome strict ablation; Lab V1 default validity gate",
        "Never mix its BC metrics with Lab V1 metrics",
    ),
    (
        "rework_tier_a", "data/processed/hero_reworks/games_valid_tier_a.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "broad filter (171 events / 96 heroes); only 500 games",
        "scripts/analyze_hero_reworks.py", "sensitivity only", "Not for training (10 pre-2026 games)",
    ),
    (
        "rework_hero_b", "data/processed/hero_reworks/games_hero_b.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "LEGACY=0 placeholders; requires DraftState.skip support",
        "scripts/build_rework_variants.py", "hero-mask ablation", "Lab V1 runner explicitly rejects hero_mask",
    ),
    (
        "rework_soft_b", "data/processed/hero_reworks/games_soft_b.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "has sample_weight column; requires --weighted",
        "scripts/build_rework_variants.py", "soft-weight ablation (BC + outcome)", "Lab V1 runner explicitly rejects weights",
    ),
    (
        "rework_hero_soft_b", "data/processed/hero_reworks/games_hero_soft_b.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "LEGACY + sample_weight", "scripts/build_rework_variants.py",
        "combined ablation", "Both restrictions of hero_b and soft_b apply",
    ),
    (
        "rework_global", "data/processed/hero_reworks/games_global.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "global cutoff 2025-09-25 (V10x->V11x)",
        "scripts/build_global_variants.py", "global-version ablation", "Only 396 train games; noisy",
    ),
    (
        "rework_global_strict_b", "data/processed/hero_reworks/games_global_strict_b.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "global cutoff + hero strict", "scripts/build_global_variants.py",
        "hardest 'golden' variant for BC/outcome", "387 train games; top1 drop",
    ),
    (
        "rework_global_hero_soft", "data/processed/hero_reworks/games_global_hero_soft_b.parquet", "game_level_bc_outcome",
        "game", "inherits kpl_games_v1", "global cutoff + LEGACY + weights", "scripts/build_global_variants.py",
        "completeness only", "Near-identical to rework_global (16 stale slots)",
    ),
    (
        "bp_decision_asof_v1", "data/processed/versioning/bp_decision_asof.parquet", "versioning_asof",
        "decision", "split column inside dataset; certified gate NOT met",
        "degraded (audit 1 pass/1 blocked/4 warn; gate 2/4); 127/133 launch dates",
        "scripts/build_rolling_dataset.py", "as-of diagnostics / sensitivity only",
        "NOT for main conclusions until certified (see ROLLING_DATA_FOUNDATION.md)",
    ),
    (
        "asof_hero_features_v1", "data/processed/versioning/asof_hero_features.parquet", "versioning_asof",
        "watermark x hero", "keyed by bp_decision_asof.feature_watermark; lag_safe flag for >=2d",
        "100% golden watermark coverage, 0 future-game leaks", "scripts/build_asof_features.py",
        "leak-free replacement for all-history pick/ban rates",
        "Filter lag_safe=1 when external-snapshot lag discipline is required",
    ),
    (
        "kpl_series_v1", "data/processed/series.parquet", "auxiliary",
        "series", "n/a", "series-level auxiliary table", "scripts/build_dataset.py",
        "series features for all lines (join by match_id)", "Do not treat as independent training rows",
    ),
    (
        "kpl_heroes_v1", "data/processed/heroes.parquet", "auxiliary",
        "hero", "n/a", "133 heroes; pick/ban rates are all-history (as-of leak)", "scripts/build_dataset.py",
        "hero metadata", "Known as-of leak shared by all methods; do not cite as clean",
    ),
    (
        "tianyuan_snapshot_20261119", "data/processed/tianyuan/2026-11-19/summary.csv", "auxiliary",
        "hero-snapshot", "queryDate=2026-11-19", "134 heroes; 30 CSV tables in same dir",
        "scripts/scrape_tianyuan.py", "hero stats / adjustment history / relations",
        "Snapshot is used as feature source, never as BP training rows",
    ),
]


def describe(path: Path) -> dict:
    rec: dict = {"bytes": path.stat().st_size}
    rec["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        rec["rows"], rec["cols"] = len(df), len(df.columns)
        for c in ("date", "as_of_date"):
            if c in df.columns:
                rec["date_range"] = [str(df[c].min())[:10], str(df[c].max())[:10]]
                break
    elif path.suffix == ".csv":
        rec["rows"], rec["cols"] = len(pd.read_csv(path)), -1
    return rec


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    entries = []
    for did, rel, line, unit, split, validity, generator, allowed, forbidden in DEFS:
        path = ROOT.parent / rel
        if not path.exists():
            entries.append({"id": did, "path": rel, "missing": True})
            continue
        entries.append({
            "id": did, "path": rel, "research_line": line, "unit": unit,
            "split_protocol": split, "validity": validity, "generator": generator,
            "allowed_use": allowed, "forbidden_use": forbidden,
            **describe(path),
        })
    registry = {
        "registry_version": "1.0",
        "note": "Different research lines use different datasets. Always declare dataset_id + split_protocol in experiment configs; never compare metrics across lines.",
        "research_lines": {
            "game_level_bc_outcome": "Our BC Agent / outcome-model experiments (8 variants)",
            "research_lab_v1": "BP Research Lab V1 benchmark (bp_dataset_v1 / forward_v1)",
            "versioning_asof": "Rolling version-integrity foundation (decision-level as-of)",
            "auxiliary": "Shared side tables; not training units",
        },
        "entries": entries,
    }
    (OUT / "registry.json").write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 数据集登记簿",
        "",
        "> 不同研究线使用不同数据集，**禁止跨线比较指标或混用切分**。",
        "> 机器可读版本：[registry.json](registry.json)，含 SHA-256，用于检测误替换。",
        "",
        "| 研究线 | 数据集 ID | 路径 | 单位 | 行数 | 有效性 |",
        "| --- | --- | --- | --- | ---: | --- |",
    ]
    for e in entries:
        if e.get("missing"):
            lines.append(f"| — | {e['id']} | `{e['path']}` (缺失) | — | — | — |")
            continue
        lines.append(
            f"| {e['research_line']} | {e['id']} | `{e['path']}` | {e['unit']} | "
            f"{e.get('rows', '-'):,} | {e['validity']} |"
        )
    lines += [
        "",
        "## 强制规则",
        "",
        "1. 每个实验配置必须声明 `dataset_id` 与 `split_protocol`；不声明视为无效实验。",
        "2. game-level（9,857 局）与 decision-level（183,448 步）不可互算指标或行数。",
        "3. BC 2026 留出、Research Lab V1 的 2026-09/10/11、outcome 的 calib/test 是三套不同切分，Top-1/3 不可横向比较。",
        "4. `sample_weight` 只存在于 soft 变体，训练时必须显式开启 `--weighted`；LEGACY=0 只存在于 hero 变体，需要 `DraftState.skip()` 支持。",
        "5. `bp_decision_asof_v1` 当前 `degraded`、审计 0/4 达标，仅可做诊断/敏感性分析，不得据此出主结论。",
        "6. 天元之弈快照是特征来源，不是 BP 训练样本；引用数据请注明出处。",
        "",
        "重建登记簿：`python scripts/build_dataset_registry.py`（任何数据集改动后都要重跑）。",
        "",
    ]
    (OUT / "registry.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[registry] {len(entries)} entries -> {OUT / 'registry.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
