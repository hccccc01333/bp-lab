"""Runner for LLM deep annotations via any OpenAI-compatible endpoint.

Configure with standard environment variables:
    LLM_API_KEY (or OPENAI_API_KEY), LLM_BASE_URL, LLM_MODEL
The credential is never printed or written to the project.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_hero_relations_llm as ann  # noqa: E402

key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
if not key:
    raise SystemExit("Set LLM_API_KEY (or OPENAI_API_KEY) before running annotations")

os.environ["ANNOTATOR_API_KEY"] = key
os.environ.setdefault(
    "ANNOTATOR_BASE_URL",
    os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1"),
)
os.environ.setdefault("ANNOTATOR_MODEL", os.environ.get("LLM_MODEL", "gpt-4o-mini"))
reasoning = os.environ.get("LLM_REASONING_EFFORT")
if reasoning:
    os.environ.setdefault("ANNOTATOR_EXTRA_BODY_JSON", json.dumps({"reasoning_effort": reasoning}))

ann.main()
