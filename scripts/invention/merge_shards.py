"""Merge the 8 parallel extraction shards into the canonical affordance file."""
import json
from pathlib import Path

BASE = Path("data/processed")
SHARDS = BASE / "invention_shards"
OUT = BASE / "invention_affordance_llm.jsonl"


def main():
    merged: dict[int, dict] = {}
    for p in sorted(SHARDS.glob("shard_*.jsonl")):
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                merged[int(r["hero_id"])] = r
                n += 1
            except Exception:
                pass
        print(f"{p.name}: {n} records")
    with OUT.open("w", encoding="utf-8") as f:
        for hid in sorted(merged):
            f.write(json.dumps(merged[hid], ensure_ascii=False) + "\n")
    print(f"merged {len(merged)} heroes -> {OUT}")


if __name__ == "__main__":
    main()
