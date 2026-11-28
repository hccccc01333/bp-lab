"""Convenience entry point: python scripts/scrape_tianyuan.py [args]."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.data.tianyuan_scraper import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
