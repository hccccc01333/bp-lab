"""LLM agent step that *uses* retrieved design-intent knowledge at decision time.

This is deliberately not a numeric feature: dev7 showed mechanism tags do not
improve the selector.  Here knowledge is consumed as retrieved evidence the
agent must check against the visible draft state and may cite in its reason.
"""
from __future__ import annotations

import json
import os
from urllib.request import Request, urlopen

from .knowledge import DesignIntentKnowledge, KnowledgeCard

# OpenAI-compatible endpoint. Configure with standard environment variables:
#   LLM_API_KEY (or OPENAI_API_KEY), LLM_BASE_URL, LLM_MODEL
BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def _key() -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY (or OPENAI_API_KEY) to use LLM features")
    return key


SYSTEM = (
    "你是王者荣耀 KPL BP 决策 agent。你会看到当前可见局面、候选英雄及其策略模型分数，"
    "以及每个候选的官方设计意图关系卡（机制/触发/边界）。"
    "规则：\n"
    "1) 关系卡是设计意图先验，不是实测胜率；禁止输出+/-多少胜率或声称已被结果验证。\n"
    "2) 必须逐条检查关系卡的 boundary 与当前可见局面是否相容；不相容就不要把它当理由。\n"
    "3) 在候选中选一个你认为最合理的，给出简短中文理由，并列出实际采用的卡片 id。\n"
    "4) 只输出 JSON：{\"hero_id\":整数,\"reason\":\"...\",\"used_card_ids\":[...],"
    "\"boundary_check\":\"...\"}。\n"
)


def decide(state, candidates: list[tuple[int, float]], kb: DesignIntentKnowledge,
           limit: int = 4, timeout: int = 120) -> dict:
    """Deliberate over shortlisted candidates using retrieved knowledge cards."""
    payload = []
    for hid, score in candidates:
        cards: list[KnowledgeCard] = kb.retrieve(state, hid, limit=limit)
        payload.append({"hero_id": int(hid), "model_score": round(float(score), 4),
                        "memos": [kb.memo(int(hid), [c], state) for c in cards]})
    side, own, enemy, is_pick = kb._picks(state)
    user = json.dumps({
        "side": side, "action": "pick" if is_pick else "ban",
        "own_picks": own, "enemy_picks": enemy,
        "candidates": payload,
    }, ensure_ascii=False)
    headers = {
        "Authorization": "Bearer " + _key(), "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL, "messages": [{"role": "system", "content": SYSTEM},
                                     {"role": "user", "content": user}],
        "temperature": 0.15, "max_tokens": 3000,
    }
    reasoning = os.environ.get("LLM_REASONING_EFFORT")
    if reasoning:
        payload["reasoning_effort"] = reasoning
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(BASE + "/chat/completions", data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    text = data["choices"][0]["message"].get("content") or ""
    try:
        answer = json.loads(text)
        answer["hero_id"] = int(answer["hero_id"])
        return answer
    except (ValueError, KeyError, TypeError):
        fallback = max(candidates, key=lambda x: x[1])[0]
        return {"hero_id": int(fallback), "reason": "知识 deliberation 输出解析失败，回退模型首选",
                "used_card_ids": [], "boundary_check": "n/a", "parse_error": text[:200]}
