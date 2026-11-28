# -*- coding: utf-8 -*-
"""Print compact UTF-8 summaries of D3 findings into a scratch text file."""
import json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "dapan_bp"
lines = []

def p(*a):
    lines.append(" ".join(str(x) for x in a))

d = json.load(open(os.path.join(OUT, "findings", "D3_combos.json"), encoding="utf-8"))
p("=== META ==="); p(json.dumps(d["meta"], ensure_ascii=False, indent=1))
p("=== LIB SIZES ===")
for k, L in d["libraries"].items():
    p(k, "pairs", L["n_pairs"], "triples", L["n_triples"], "FDR05", L["n_pairs_fdr05"])
p("=== KPL RECENT TOP PAIRS BY SUPPORT ===")
for v in d["kpl_top"]["pairs_by_support"][:25]:
    p(f"{v['label']:<18} n={v['n']:<4} wr={v['wr']:.3f} CI={v['ci95']} "
      f"lift={v['lift_member']:+.3f} FDR={v.get('fdr05')} p={v['p_vs_050']:.3f}")
p("=== KPL RECENT TOP PAIRS BY LIFT ===")
for v in d["kpl_top"]["pairs_by_lift_member"][:20]:
    p(f"{v['label']:<18} n={v['n']:<4} wr={v['wr']:.3f} lift={v['lift_member']:+.3f} "
      f"FDR={v.get('fdr05')} partner={v['official_partner']} diff={v['difficulty']}")
p("=== KPL RECENT TRIPLES BY SUPPORT ===")
for v in d["kpl_top"]["triples_by_support"][:20]:
    p(f"{v['label']:<30} n={v['n']:<4} wr={v['wr']:.3f} lift={v['lift_member']:+.3f}")
p("=== FRESH TOP PAIRS BY SUPPORT ===")
for v in d["fresh_top"]["pairs_by_support"][:25]:
    p(f"{v['label']:<20} n={v['n']:<4} wr={v['wr']:.3f} lift={v['lift_member']:+.3f}")
p("=== FRESH TOP PAIRS BY SHRUNK WR ===")
for v in d["fresh_top"]["pairs_by_shrunk_wr"][:15]:
    p(f"{v['label']:<20} n={v['n']:<4} wr={v['wr']:.3f} shrink={v['wr_shrink']:.3f} lift={v['lift_member']:+.3f}")
p("=== CROSS: KPL TOP25 -> FRESH ===")
rows = d["cross"]["kpl_top25_in_fresh"]["rows"]
p("n with dst_n>=10:", sum(1 for r in rows if (r["dst_n"] or 0) >= 10), "of", len(rows))
for r in rows[:25]:
    p(f"{r['label']:<18} KPL n={r['src_n']:<4} wr={r['src_wr']:.3f} | dapan n={r['dst_n']:<4} "
      f"wr={r['dst_wr']} lift={r['dst_lift']}")
p("=== CROSS: FRESH TOP25 -> KPL ===")
rows = d["cross"]["fresh_top25_in_kpl"]["rows"]
p("n with dst_n>=10:", sum(1 for r in rows if (r["dst_n"] or 0) >= 10), "of", len(rows))
for r in rows[:25]:
    p(f"{r['label']:<20} fresh n={r['src_n']:<4} wr={r['src_wr']:.3f} | KPL n={r['dst_n']:<4} "
      f"wr={r['dst_wr']} lift={r['dst_lift']}")
p("=== OVERLAP / STRENGTH ===")
p(json.dumps(d["overlap"], ensure_ascii=False))
p(json.dumps(d["strength_comparison"], ensure_ascii=False))

with open(os.path.join(OUT, "reports", "D3_scratch.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("wrote scratch", len(lines), "lines")
