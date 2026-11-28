"""Score the blind-eval sheet with the full preregistered metric set.

Extends score_blind_eval.py (which only reports judge==coach) with:
random baseline, Wilson CI, exact binomial test, judge/selector overlap,
and per-phase breakdown.  Protocol: docs/blind_eval_prereg.md.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path


def parse_sheet(html: Path) -> dict[int, list[str]]:
    text = html.read_text(encoding="utf-8")
    out: dict[int, list[str]] = {}
    parts = re.split(r'<div class="card" id="q(\d+)">', text)
    for i in range(1, len(parts), 2):
        qid = int(parts[i])
        block = parts[i + 1]
        opts = re.findall(r'value="(\d+)">\s*([^<]+?)\s*</label>', block)
        out[qid] = [name for _, name in sorted(opts, key=lambda x: int(x[0]))]
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def binom_tail(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i)
               for i in range(k, n + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--key", type=Path, default=Path("reports/blind_eval_nov_key.json"))
    ap.add_argument("--sheet", type=Path, default=Path("reports/blind_eval_nov.html"))
    ap.add_argument("--answers", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("reports/blind_eval_scored.json"))
    args = ap.parse_args()

    key = {k["card"]: k for k in json.loads(args.key.read_text(encoding="utf-8"))}
    answers = {a["card"]: a["choice"] for a in json.loads(args.answers.read_text(encoding="utf-8"))}
    options = parse_sheet(args.sheet)
    valid = [(c, ch) for c, ch in answers.items()
             if ch is not None and c in key and c in options and ch < len(options[c])]
    n = len(valid)

    stats: dict = {"answered": n, "n_cards": len(key)}
    if n:
        hits = sum(ch == key[c]["coach_option"] for c, ch in valid)
        sel = {c: [str(x) for x in key[c]["selector_options"]] for c, _ in valid}
        in_sel = sum(options[c][ch] in sel[c] for c, ch in valid)
        is_top1 = sum(options[c][ch] == sel[c][0] for c, ch in valid if sel[c])
        rnd = sum(1 / len(options[c]) for c, _ in valid) / n
        lo, hi = wilson(hits, n)
        pval = binom_tail(hits, n, rnd)
        stats["judge_matches_coach"] = hits / n
        stats["judge_matches_coach_ci95"] = [lo, hi]
        stats["random_baseline"] = rnd
        stats["exact_binomial_p_one_sided"] = pval
        stats["judge_in_selector_top3"] = in_sel / n
        stats["judge_is_selector_top1"] = is_top1 / n
        for kind in ("ban", "pick"):
            sub = [(c, ch) for c, ch in valid if key[c]["kind"] == kind]
            if sub:
                h = sum(ch == key[c]["coach_option"] for c, ch in sub)
                stats[f"judge_matches_coach_{kind}"] = h / len(sub)
                stats[f"n_{kind}"] = len(sub)
        if n >= 30:
            if lo > rnd and stats["judge_in_selector_top3"] >= 0.70:
                stats["verdict"] = "POSITIVE_AI_IN_EXPERT_SET"
            elif lo > rnd:
                stats["verdict"] = "SYSTEMATIC_DISAGREEMENT"
            else:
                stats["verdict"] = "NO_EVIDENCE"
        else:
            stats["verdict"] = "INSUFFICIENT_SAMPLE"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"[score] wrote {args.out}")


if __name__ == "__main__":
    main()
