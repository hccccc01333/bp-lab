"""滚动 golden dataset 构建 CLI（默认 dry-run）。

用法
----
    python scripts/build_rolling_dataset.py                      # dry-run，只刷新报告
    python scripts/build_rolling_dataset.py --publish            # gate 通过才发布
    python scripts/build_rolling_dataset.py --as-of 2026-11-19 --lag-days 2

设计要点
--------
* 默认 dry-run：不写版本表、不写 manifest、不写 published 标记。
* 发布由 ``kplbp.versioning.rolling.build_rolling`` 统一编排；本脚本只负责
  CLI 参数与结果打印，不自行拼 manifest。
* 依赖的 ingest / audit 未落地时自动降级为模拟流程，并在报告中标注。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# 允许从仓库根目录直接运行（无需安装为 package）。
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


def _default_path(rel: str) -> str:
    return str(_ROOT / rel)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="构建滚动 golden dataset（bp_decision_asof）")
    p.add_argument("--camp-dir", default=_default_path("data/external/camp_hero_versions"),
                   help="Camp 英雄版本 JSON 目录")
    p.add_argument("--adjustments", default=_default_path("data/processed/tianyuan/2026-11-19/adjustments.csv"))
    p.add_argument("--details", default=_default_path("data/processed/tianyuan/2026-11-19/adjustment_details.csv"))
    p.add_argument("--games", default=_default_path("data/processed/games.parquet"))
    p.add_argument("--versioning-dir", default=_default_path("data/processed/versioning"))
    p.add_argument("--as-of", default="2026-11-19",
                   help="构建快照日期（as-of；晚于该时刻的比赛不进入决策集）")
    p.add_argument("--lag-days", type=int, default=1,
                   help="特征安全滞后天数（默认 1，见 reports/leak_audit.md）")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true", help="gate 通过时发布新 data_version")
    mode.add_argument("--dry-run", action="store_true", help="只构建并写报告（默认）")
    return p


def load_games(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df.attrs["source_path"] = str(Path(path))
    return df


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    publish = bool(args.publish and not args.dry_run)
    from kplbp.versioning.rolling import build_rolling, REPORT_PATH

    games_path = Path(args.games)
    games = load_games(games_path) if games_path.exists() else pd.DataFrame()

    result = build_rolling(
        camp_dir=Path(args.camp_dir),
        adjustments=Path(args.adjustments),
        details=Path(args.details),
        games=games,
        versioning_dir=Path(args.versioning_dir),
        as_of=args.as_of,
        lag_days=args.lag_days,
        publish=publish,
    )
    summary = {
        "status": result["status"],
        "gate": result["gate"],
        "hard_blocks": result["gate_reasons"],
        "warnings": result.get("warnings", []),
        "dataset_quality": result.get("dataset_quality"),
        "data_version": result["data_version"],
        "previous_data_version": result["previous_data_version"],
        "table_data_version": result.get("table_data_version"),
        "new_events": result["new_events"],
        "new_revisions": result["new_revisions"],
        "new_golden_rows": result.get("new_golden_rows"),
        "simulated": result["simulated"],
        "report": str(REPORT_PATH),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if result["gate"] == "PASS" or not publish else 2


if __name__ == "__main__":
    raise SystemExit(main())
