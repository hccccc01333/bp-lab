"""Build a v25-style selector cache over the FULL history window.

This exists only to answer the window-ablation question: does training the
deployed selector on 2024-10..2026-08 (full history) hurt 2026-10 performance
relative to the deployed short window (2026-08..09)?

Reuses v25.main verbatim by patching sys.argv; v25 already rebuilds its cache
when the split key changes. We keep v25's training output but only need the cache.

Usage: python scripts/build_fullhist_cache.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Optional venv site-packages for deps missing from the current interpreter;
# path is environment-specific. Set PY_SITE_PACKAGES to your venv's site-packages.
_site = os.environ.get("PY_SITE_PACKAGES")
if _site:
    sys.path.insert(0, _site)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_selector_v25 as v25

if __name__ == "__main__":
    sys.argv = [
        "evaluate_selector_v25.py",
        "--train-start", "2024-10-01",
        "--train-end", "2026-08-01",
        "--val-start", "2026-09-01",
        "--val-end", "2026-10-01",
        "--test-start", "2026-10-01",
        "--test-end", "2026-11-01",
        "--cache", "runs/selector_v25_cache_fullhist.pt",
        "--out-prefix", "reports/_fullhist_v25",
        "--model-out-prefix", "runs/_fullhist_v25",
        "--variants", "base",
        "--phases", "ban", "pick",
        "--seeds", "42",
    ]
    v25.main()
