"""Build v3 dataset: v1's plain-text prompt + the 44-dim selector features.

v1/v2 failed because the 0.6B model cannot read numbers from Chinese text.
v3 injects the features as embeddings instead, so the prompt goes back to plain
text (no numeric tokens) and each record carries `feats` = [n_cand, 44], the
exact same feature rows the selector used (from runs/selector_loto_rows.pt).

Alignment: v1 records store `id` (global decision index di) and `cand_idx`
(table indices). The cache rows store the same `di` and `x` = [n_cand, 44],
row-aligned with `cand`. We join on `di`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kplbp.paths import PROCESSED_DIR, RUNS_DIR, REPORTS_DIR

SRC = PROCESSED_DIR / "llm_bp_dataset.jsonl"       # plain-text prompt, v1
ROWS = RUNS_DIR / "selector_loto_rows.pt"
OUT = PROCESSED_DIR / "llm_bp_dataset_v3.jsonl"
STATS = REPORTS_DIR / "llm_bp_dataset_v3_stats.json"


def main() -> None:
    recs = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    blob = torch.load(ROWS, map_location="cpu", weights_only=False)
    rows = blob["rows"]["wide"]
    row_by_di = {int(r["di"]): r for r in rows}

    out = []
    stats = {"n": 0, "missing_di": 0, "len_mismatch": 0,
             "feat_dim": None, "max_cand": 0}
    for r in recs:
        di = int(r["id"])
        if di not in row_by_di:
            stats["missing_di"] += 1
            continue
        row = row_by_di[di]
        x = row["x"]                       # [n_cand, 44]
        cand_idx = [int(c) for c in row["cand"]]
        if len(cand_idx) != x.shape[0] or x.shape[1] != 44:
            stats["len_mismatch"] += 1
            continue
        # v1 record cand_idx must match the cache row's cand (same pool/order)
        if cand_idx != r["cand_idx"]:
            stats["len_mismatch"] += 1
            continue
        feats = x.float().numpy().tolist()  # nested list [n_cand][44]
        rec = dict(r)
        rec["feats"] = feats
        rec["feat_dim"] = 44
        out.append(rec)
        stats["n"] += 1
        stats["feat_dim"] = 44
        stats["max_cand"] = max(stats["max_cand"], x.shape[0])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for rec in out:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] wrote {len(out)} records -> {OUT} stats={stats}", flush=True)


if __name__ == "__main__":
    main()
