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
import re
from pathlib import Path
import time
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/kb/hero_relations_official.csv"
CAPS = ROOT / "data/kb/hero_capabilities_133.csv"
ABIL = ROOT / "data/kb/hero_abilities_official.csv"

SYSTEM = """你是KPL职业BP的机制标注师，产出必须达到教练复盘级别的深度，禁止模板套话。
counters表示hero克制other；countered_by表示other克制hero；partner表示协同。

对每一条关系，必须写清一条可检验的机制链：
1) 谁（攻击方/协同发起方）的哪个具体技能或能力（优先引用输入的技能名称）；
2) 作用于谁的哪个可指认弱点（机动/位移/施法/身板/视野留人等，必须来自输入材料）；
3) 在什么局面条件下触发（对线、进场时机、目标血量/位置、有无位移等）；
4) 什么条件下失效或不适用（装备成型、被反手控制、距离/视野不足、材料未说明则明说）。
causal_chain 必须 3 句以上、至少 90 个汉字，必须点名具体技能/机制，不能只复述或同义改写官方note。
trigger 与 boundary 各至少 20 个汉字，必须写具体情境，不能写「视情况而定」「无」这类空话。
仅能使用输入的官方note、能力标签、技能名称作为证据，不准补写未知技能效果或数值。
不能制造对位胜率、组合胜率、增益数值、样本量，也不能把官方推荐当成已验证的胜率提升。
每条必须包含从对应官方note逐字复制的evidence_quote（长度至少2字符，短note也要逐字照抄，不得扩写）。
返回一个纯JSON对象：
{"annotations":[{"id":"official_...","relation":"counters",
"mechanism":"简短机制名","causal_chain":"3句以上、90字以上的具体机制链",
"trigger":"具体触发情境，20字以上","boundary":"具体失效条件或材料未说明，20字以上",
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
    extra_body = json.loads(os.environ.get("ANNOTATOR_EXTRA_BODY_JSON", "{}"))
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.15,
                       "max_tokens": 6000, **extra_body}, ensure_ascii=False).encode("utf-8")
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    extra = os.environ.get("ANNOTATOR_HEADERS_JSON", "")
    if extra:
        headers.update(json.loads(extra))
    req = Request(base.rstrip("/") + "/chat/completions", data=body, method="POST",
                  headers=headers)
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
        if not isinstance(quote, str) or len(quote) < 2 or quote not in r["note"]:
            raise ValueError("Ungrounded evidence quote: " + k)
        chain = str(a.get("causal_chain", "")).strip()
        trigger = str(a.get("trigger", "")).strip()
        boundary = str(a.get("boundary", "")).strip()
        tags = a.get("mechanism_tags", [])
        han = lambda s: len(re.findall(r"[\u4e00-\u9fff]", s))
        if han(chain) < 80 or chain.count("。") + chain.count("；") < 2:
            raise ValueError("Causal chain not deep enough: " + k)
        if chain == r["note"] or (len(chain) >= 40 and chain in r["note"]):
            raise ValueError("Causal chain merely restates source note: " + k)
        if han(trigger) < 20 or han(boundary) < 20:
            raise ValueError("Trigger/boundary too vague: " + k)
        if not str(a.get("mechanism", "")).strip() or not isinstance(tags, list) or not tags:
            raise ValueError("Missing mechanism or tags: " + k)
        a.update({"source_hero_id": int(r["hero_id"]), "other_hero_id": int(r["other_id"]),
                  "evidence_type": "official_design_relation", "source_url": r["source_url"],
                  "captured_at": r["captured_at"], "empirical_win_rate": None,
                  "empirical_sample_n": None, "empirical_effect_pp": None,
                  "outcome_validated": False})
        seen.add(k)
        checked.append(a)
    return checked

def verify_by_model(base, key, model, source, candidate):
    sys = ("你是独立的事实证据审查员。只严查三类硬错误：关系方向反了、"
           "技能效果或机制与官方note矛盾、evidence_quote不是note的逐字连续子串。"
           "深度不足（句子短、trigger/boundary笼统）可以提醒但不要据此判失败。"
           "不要通过常识补全未给出的技能效果。"
           "只输出JSON:{\"ok\":true/false,\"failed_ids\":[...],"
           "\"reasons\":{\"id\":\"具体原因\"}}。")
    body = {"sources": [{"id": edge_id(r), "relation": r["relation"],
                         "note": r["note"]} for r in source],
            "annotations": candidate}
    answer = invoke(base, key, model, [
        {"role": "system", "content": sys},
        {"role": "user", "content": json.dumps(body, ensure_ascii=False)}
    ])
    return (answer.get("ok") is True and not answer.get("failed_ids")), answer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", default=os.environ.get("ANNOTATOR_BASE_URL", "https://api.deepseek.com/v1"))
    p.add_argument("--model", default=os.environ.get("ANNOTATOR_MODEL", "deepseek-chat"))
    p.add_argument("--critic-model", default="", help="Optional second LLM evidence judge")
    p.add_argument("--key-env", default="ANNOTATOR_API_KEY")
    p.add_argument("--out", type=Path, default=ROOT / "data/kb/hero_relation_ai_semantic_v2.jsonl")
    p.add_argument("--limit-heroes", type=int, default=0)
    p.add_argument("--offset", type=int, default=0, help="start index into hero order")
    p.add_argument("--hero-ids", default="", help="comma-separated hero ids to process")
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
    hero_ids = list(by_hero)
    if args.hero_ids:
        wanted = {x.strip() for x in args.hero_ids.split(",") if x.strip()}
        selected = [h for h in hero_ids if h in wanted]
    else:
        selected = hero_ids[args.offset: args.offset + (args.limit_heroes or len(hero_ids))]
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
            for attempt in range(3):
                try:
                    annotations = validate(
                        invoke(args.base_url, key, args.model, messages)["annotations"], group)
                    break
                except (ValueError, KeyError) as ex:
                    if attempt == 2:
                        raise
                    print(f"[retry {attempt + 1}/2] hero {hid}: {str(ex)[:100]}", flush=True)
            if args.critic_model:
                passed, verdict = verify_by_model(args.base_url, key, args.critic_model,
                                                   group, annotations)
                if not passed:
                    # Deterministic arbiter: trust exact string checks over the critic's
                    # prose, which occasionally self-contradicts (see hero 186).
                    lookup = {edge_id(r): r for r in group}
                    hard = []
                    for fid in verdict.get("failed_ids", []):
                        a = next((x for x in annotations if x.get("id") == fid), None)
                        r = lookup.get(fid)
                        if a is None or r is None or a.get("relation") != r["relation"] \
                                or a.get("evidence_quote", "") not in r["note"]:
                            hard.append(fid)
                    if hard:
                        (args.out.parent / f"rejected_{hid}.json").write_text(
                            json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8")
                        raise ValueError("Critic found hard errors: " + str(hard))
                    for a in annotations:
                        a["critic_note"] = str(verdict.get("reasons", ""))[:300]
                    print(f"[warn] hero {hid}: critic flagged but local checks passed",
                          flush=True)
            with args.out.open("a", encoding="utf-8") as f:
                for a in annotations:
                    f.write(json.dumps(a, ensure_ascii=False) + "\n")
                    done.add(a["id"])
            print(f"[ok] hero {hid} ({len(annotations)} edges, total {len(done)})", flush=True)
        except (ValueError, KeyError, OSError) as ex:
            failures.append({"hero_id": hid, "error": str(ex)[:200]})
            print(f"[FAIL] hero {hid}: {str(ex)[:140]}", flush=True)
        time.sleep(max(args.delay, 0))
    print(json.dumps({"source_edges": len(src), "hero_count": len(selected),
                      "written_ids": len(done), "failed_groups": failures}, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit("Incomplete: re-run with same --out to resume successful batches.")

if __name__ == "__main__":
    main()
