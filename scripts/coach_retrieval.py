"""Retrieval-augmented coaching: find similar historical hands + their coach intent.

During evaluation we EXCLUDE the target game from the library (leave-one-game-out)
so retrieval must generalize from other games, not memorize the answer.
"""
import json

LIB = json.load(open("data/processed/coach_cases.json", encoding="utf-8"))


def similarity(q, c):
    s = 0.0
    if q["action"] == c["action"]:
        s += 2.0
    if q["side"] == c["side"]:
        s += 1.0
    # hero-set overlap (the situation context)
    qh = set(q.get("own_picks", [])) | set(q.get("enemy_picks", []))
    ch = set(c.get("own_picks", [])) | set(c.get("enemy_picks", []))
    if qh or ch:
        s += 2.0 * len(qh & ch) / len(qh | ch)
    # same hero (ban/pick target) is a strong signal for 'same kind of decision'
    if q["hero"] == c["hero"]:
        s += 2.0
    # step phase (early ban 0-3 / early pick 4-9 / late ban 10-15 / late pick 16-19)
    ps = lambda st: 0 if st <= 3 else 1 if st <= 9 else 2 if st <= 15 else 3
    if ps(q["step"]) == ps(c["step"]):
        s += 1.0
    return s


def retrieve(query, exclude_game=None, topk=5):
    pool = [c for c in LIB if c["game"] != exclude_game]
    scored = sorted(((similarity(query, c), c) for c in pool), key=lambda x: -x[0])
    return [(round(sc, 2), c["game"], c["step"], c["hero"], c["intent"]) for sc, c in scored[:topk]]
