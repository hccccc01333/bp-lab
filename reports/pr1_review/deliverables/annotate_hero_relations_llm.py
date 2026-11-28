#!/usr/bin/env python3
"""AI coach-style annotation grounded in official relation notes.

OpenAI-compatible API required. No synthetic win rates or human labeling.
A second model may critique every batch before acceptance.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/kb/hero_relations_official.csv"
CAPS = ROOT / "data/kb/hero_capabilities_133.csv"
ABIL = ROOT / "data/kb/hero_abilities_official.csv"

SYSTEM = """你是KPL职业BP的机制标注师。像教练一样逐条理解官方关系理由。
counters表示hero克制other；countered_by表示other克制hero；partner表示协同。
解释谁通过何种技能机制针对谁的弱点、何时触发、何时失效，不能只换词复述。
仅能使用输入的官方note、能力标签、技能名称作为证据，不准补写未知技能效果。
不能制造对位胜率、组合胜率、增益数值、样本量，也不能把官方推荐当成已验证的胜率提升。
每条必须包含从对应官方note逐字复制的evidence_quote（长度至少4字符）。
返回一个纯JSON对象：
{"annotations":[{"id":"official_...","relation":"counters",
"mechanism":"简短机制名","causal_chain":"2-3句具体中文机制解释",
"trigger":"适用情境/触发条件","boundary":"不适用的情况或材料未说明",
"evidence_quote":"原文连续子串","mechanism_tags":["机制标签"]}]}
不能输出其他文字。
"""

def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def edge_id(r):
    return "official_{hero_id}_{relation}_{rank}_{other_id}".format(**r)

def profile(row):
    if not row:
        return {"role": None, "style": None, "capabilities": []}
    ignored = {"hero_id", "hero_name", "default_role", "default_style"}
    return {
        "role": row.get("default_role"), "style": row.get("default_style"),
        "capabilities": [k for k, v in row.items() if k not in ignored and v == "1"],
    }

def invoke(base, key, model, messages):
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.15},
                      ensure_ascii=False).encode("utf-8")
    req = Request(base.rstrip("/") + "/chat/completions", data=body, method="POST",
                  headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    with urlopen(req, timeout=150) as response:
        result = json.loads(response.read().decode("utf-8"))
    answer = result["choices"][0]["message"]["content"]
    if isinstance(answer, list):
        answer = "".join(x.get("text", "") for x in answer if isinstance(x, dict))
    answer = (answer or "").strip()
    if answer.startswith(chr(96) * 3):
        answer = answer.split("\n", 1)[1].rsplit(chr(96) * 3, 1)[0].strip()
    return json.loads(answer)

def validate(items, source):
    if not isinstance(items, list) or len(items) != len(source):
        raise ValueError("Model returned wrong number of edges")
    lookup = {edge_id(r): r for r in source}
    seen = set()
    checked = []
    for a in items:
        k = a.get("id")
        if k not in lookup or k in seen:
            raise ValueError("Invalid or duplicate id: " + str(k))
        r = lookup[k]
        if a.get("relation") != r["relation"]:
            raise ValueError("Reversed relation: " + k)
        quote = a.get("evidence_quote", "")
        if not isinstance(quote, str) or len(quote) < 4 or quote not in r["note"]:
            raise ValueError("Ungrounded evidence quote: " + k)
        if len(str(a.get("causal_chain", "")).strip()) < 12:
            raise ValueError("Missing mechanism explanation: " + k)
        a.update({"source_hero_id": int(r["hero_id"]), "other_hero_id": int(r["other_id"]),
                  "evidence_type": "official_design_relation", "source_url": r["source_url"],
                  "captured_at": r["captured_at"], "empirical_win_rate": None,
                  "empirical_sample_n": None, "empirical_effect_pp": None,
                  "outcome_validated": False})
        seen.add(k)
        checked.append(a)
    return checked

def verify_by_model(base, key, model, source, candidate):
    sys = ("你是独立的事实证据审查员。严查关系方向、技能效果和触发条件，"
           "每个causal_chain必须由原文note直接支持。不要通过常识补全。"
           "只输出JSON:{\"ok\":true/false,\"failed_ids\":[...]}。")
    body = {"sources": [{"id": edge_id(r), "relation": r["relation"],
                         "note": r["note"]} for r in source],
            "annotations": candidate}
    answer = invoke(base, key, model, [
        {"role": "system", "content": sys},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)}
    ])
    return answer.get("ok") is True and not answer.get("failed_ids")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.environ.get("ANNOTATOR_BASE_URL", "https://api.deepseek.com/v1"))
    p.add_argument("--model", default=os.environ.get("ANNOTATOR_MODEL", "deepseek-chat"))
    p.add_argument("--critic-model", default="", help="Optional second LLM evidence judge")
    p.add_argument("--key-env", default="ANNOTATOR_API_KEY")
    p.add_argument("--out", type=Path, default=ROOT / "data/kb/hero_relation_ai_semantic_v2.jsonl")
    p.add_argument("--limit-heroes", type=int, default=0)
    p.add_argument("--delay", type=float, default=0.5)
    args = p.parse_args()
    key = os.environ.get(args.key_env, "")
    if not key:
        raise SystemExit("Missing API credential: " + args.key_env)
    src = load_csv(SOURCE)
    caps = {r["hero_id"]: r for r in load_csv(CAPS)}
    abilities = {r["hero_id"]: r for r in load_csv(ABIL)}
    by_hero = {}
    for r in src:
        by_hero.setdefault(r["hero_id"], []).append(r)
    selected = list(by_hero)[:args.limit_heroes or None]
    done = set()
    if args.out.is_file():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    for hid in selected:
        group = by_hero[hid]
        if all(edge_id(r) in done for r in group):
            continue
        data = []
        for r in group:
            data.append({
                "id": edge_id(r), "hero": r["hero_name"], "other": r["other_name"],
                "relation": r["relation"], "official_note": r["note"],
                "hero_profile": profile(caps.get(r["hero_id"])),
                "other_profile": profile(caps.get(r["other_id"])),
                "hero_skill_names": abilities.get(r["hero_id"], {}).get("skill_names", ""),
                "other_skill_names": abilities.get(r["other_id"], {}).get("skill_names", ""),
            })
        try:
            messages = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": json.dumps({"relations": data}, ensure_ascii=False)}]
            annotations = validate(invoke(args.base_url, key, args.model, messages)["annotations"], group)
            if args.critic_model and not verify_by_model(args.base_url, key, args.critic_model, group, annotations):
                raise ValueError("Independent model rejected this hero batch")
            with args.out.open("a", encoding="utf-8") as f:
                for a in annotations:
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")
                    done.add(a["id"])
        except (ValueError, KeyError, OSError) as ex:
            failures.append({"hero_id": hid, "error": str(ex)[:200]})
        time.sleep(max(args.delay, 0))
    print(json.dumps({"source_edges": len(src), "hero_count": len(selected),
                      "written_ids": len(done), "failed_groups": failures}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit("Incomplete: re-run with same --out to resume successful batches.")

if __name__ == "__main__":
    main()
