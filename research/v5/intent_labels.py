"""Deterministic intent_type labeling from coach review text (rule-based, reproducible).

NO LLM involved.  The coach's own text is the ground truth; we only bucket it
into the intent taxonomy defined by the user's BP thinking framework.  Multiple
keywords can fire; we keep a primary label (priority order) plus all matched
tags for audit.  'plain' = no reasoning suffix.

Taxonomy (from docs/BP_THINKING_FRAMEWORK.md / EXPERT_BP_GAME_THEORY.md):
  system_point_deny  - 体系点/强控不给对手
  strength_deny      - 强势点/强度/用过不给/胜率高/胜率在线
  combo_pick         - 自己这边凑组合（配套/盾山艾琳/乔奎）
  combo_break        - 拆对手组合
  counter            - 机制克制/反制/防突进/打某核
  gap_fill           - 补缺口（前排/坦度/位置）
  carry_priority     - 后期核/压宝/切C/站边
  deception          - 诱饵/摇摆/变阵/假装/伪装
  protect            - 保护/复活/霸体/解控/自保
  plain              - 无推理后缀
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

COACH_CASES = Path("data/processed/coach_cases.json")

# Priority: first matching rule wins as primary label.
RULES: list[tuple[str, list[str]]] = [
    ("deception",   ["诱饵", "假装", "伪装", "变阵", "反制之克制", "中计"]),
    ("combo_break", ["拆", "拆组合"]),
    ("combo_pick",  ["配套", "组合", "乔奎", "盾山艾琳", "合体", "配射", "保射"]),
    ("system_point_deny", ["体系点", "强控", "不放", "不给"]),
    ("strength_deny", ["强度", "用过", "胜率高", "胜率在线", "强势", "不想放", "必ban", "不能放", "压到底"]),
    ("counter",     ["克制", "反制", "防", "打野", "针对", "切", "解控", "打敖隐", "打盾山"]),
    ("gap_fill",    ["补", "缺", "坦度", "前排", "只剩"]),
    ("carry_priority", ["后期核", "压宝", "切C", "站边", "射核", "野核", "宝"]),
    ("protect",     ["保护", "复活", "霸体", "自保", "防海月", "防突进"]),
]

LABELS = [name for name, _ in RULES] + ["plain"]


def label_intent(intent: str) -> tuple[str, list[str]]:
    """Return (primary, all_tags)."""
    tags = [name for name, kws in RULES if any(k in intent for k in kws)]
    primary = tags[0] if tags else "plain"
    return primary, tags


def load_labeled() -> list[dict]:
    cases = json.loads(COACH_CASES.read_text(encoding="utf-8"))
    out = []
    for c in cases:
        primary, tags = label_intent(str(c["intent"]))
        out.append({**c, "intent_type": primary, "intent_tags": tags})
    return out


if __name__ == "__main__":
    rows = load_labeled()
    print("total", len(rows))
    print("primary distribution:", dict(Counter(r["intent_type"] for r in rows)))
    tagc = Counter(t for r in rows for t in r["intent_tags"])
    print("tag co-occurrence:", dict(tagc))
    print("\n--- samples per label ---")
    for lab in LABELS:
        ex = [r for r in rows if r["intent_type"] == lab][:2]
        if ex:
            print(lab, "->", [(e["game"], e["step"], e["intent"][:40]) for e in ex])
