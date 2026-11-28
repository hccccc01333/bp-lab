"""Project and source-data paths.

The source project is read-only. All derived artifacts are written under
``data/processed``, ``data/models``, ``runs`` and ``reports`` in this repo.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = DATA_DIR / "models"
RUNS_DIR = PROJECT_ROOT / "runs"
REPORTS_DIR = PROJECT_ROOT / "reports"
CONFIGS_DIR = PROJECT_ROOT / "configs"

# Read-only source project (external KPL win-rate prediction dataset).
# Its location is environment-specific and is NEVER hard-coded here. Set the
# KPL_SOURCE_ROOT environment variable (or override SOURCE_* below) to point at
# your local copy. A neutral default is used only so imports don't fail.
SOURCE_PROJECT = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source"))
SOURCE_GAMES = SOURCE_PROJECT / "data" / "processed" / "prematch_games_raw.jsonl"
SOURCE_SERIES = SOURCE_PROJECT / "data" / "processed" / "prematch_series_raw.csv"
SOURCE_LEAGUES = SOURCE_PROJECT / "data" / "history" / "leagues.json"
SOURCE_PLAYERS = SOURCE_PROJECT / "data" / "processed" / "players.csv"
SOURCE_BP = SOURCE_PROJECT / "data" / "processed" / "bp.csv"
SOURCE_RAW_BATTLES = SOURCE_PROJECT / "data" / "raw"

GAMES_PARQUET = PROCESSED_DIR / "games.parquet"
SERIES_PARQUET = PROCESSED_DIR / "series.parquet"
HEROES_PARQUET = PROCESSED_DIR / "heroes.parquet"
LEAGUES_PARQUET = PROCESSED_DIR / "leagues.parquet"
AUDIT_JSON = REPORTS_DIR / "data_audit.json"
AUDIT_MD = REPORTS_DIR / "data_audit.md"


def ensure_dirs() -> None:
    for p in (PROCESSED_DIR, MODELS_DIR, RUNS_DIR, REPORTS_DIR,
              REPORTS_DIR / "figures", RUNS_DIR / "ppo"):
        p.mkdir(parents=True, exist_ok=True)
