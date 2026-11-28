"""Build the derived KPL draft dataset and data audit.

Usage:
    python scripts/prepare_data.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.data.build_dataset import main  # noqa: E402

if __name__ == "__main__":
    main()
