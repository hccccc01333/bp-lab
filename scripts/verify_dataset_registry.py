"""Verify that on-disk datasets still match the registered SHA-256 hashes."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REGISTRY = Path("research/datasets/registry.json")


def main() -> int:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    problems = []
    for entry in registry["entries"]:
        if entry.get("missing"):
            problems.append(f"MISSING  {entry['id']}: {entry['path']}")
            continue
        path = Path(entry["path"])
        if not path.exists():
            problems.append(f"MISSING  {entry['id']}: {entry['path']}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            problems.append(f"CHANGED  {entry['id']}: {entry['path']}")
    if problems:
        print("Dataset registry verification FAILED:")
        print("\n".join(problems))
        print("Run scripts/build_dataset_registry.py if the change was intentional.")
        return 1
    print(f"Dataset registry OK: {len(registry['entries'])} entries match SHA-256")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
