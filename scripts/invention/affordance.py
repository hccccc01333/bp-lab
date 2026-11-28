"""Mechanism (affordance) representation + LLM extraction.

The idea: represent a hero by WHAT IT DOES (provides / requires), not by its ID.
A combo is then scored by affordance complementarity, which generalizes to
hero pairs that have never appeared in KPL history.

Vocabulary is fixed so scoring is deterministic and comparable across heroes.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REL_JSONL = ROOT / "data/processed/official_hero_relations.jsonl"
CAP_CSV = ROOT / "data/kb/hero_capabilities_133.csv"
OUT = ROOT / "data/processed/invention_affordance_llm.jsonl"

PROVIDES = [
    "前排", "承伤", "开团", "反开", "保护", "控制", "爆发", "持续输出",
    "消耗", "机动", "切入", "清线", "带线", "续航", "推进", "支援",
    "入侵", "收割", "团队增益", "视野",
]
# A capability "satisfies" a need; this is the bridge between provides/requires.
SATISFIES = {
    "前排": "需要前排", "承伤": "需要前排", "开团": "需要开团",
    "反开": "需要保护", "保护": "需要保护", "控制": "需要控制衔接",
    "爆发": "需要爆发补伤害", "持续输出": "需要持续输出",
    "消耗": "需要消耗", "机动": "需要位移", "切入": "需要切入",
    "清线": "需要清线", "带线": "需要带线", "续航": "需要续航",
    "推进": "需要推进", "支援": "需要支援", "入侵": "需要入侵",
    "收割": "需要收割", "团队增益": "需要团队增益", "视野": "需要视野",
}
REQUIRES = sorted(set(SATISFIES.values()))
VULN = ["突进", "远程消耗", "硬控", "爆发", "持续输出", "被反开", "无位移"]


def load_official() -> dict[int, dict]:
    out: dict[int, dict] = {}
    for line in REL_JSONL.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[int(r["hero_id"])] = r
    return out


FEWSHOT = '''示例（钟馗，注意 provides 只列有直接证据的 4 项，其余全部省略）：
{"hero_id":175,"provides":{"开团":{"s":1,"e":"二技能钩子拉人至身前"},"控制":{"s":1,"e":"钩子与大招持续晕眩"},"承伤":{"s":0.5,"e":"被动爆炸与体型"},"收割":{"s":0.5,"e":"大招16段吞噬伤害"}},"requires":["需要爆发补伤害"],"evidence_requires":{"需要爆发补伤害":"官方搭档理由称钩子命中后需高爆发队友秒杀"},"vulnerable_to":["突进","无位移"],"mechanism_note":"钩子远程拉人制造静态目标，需爆发队友跟进秒杀。'''


def build_prompt(rec: dict) -> str:
    skills = "\n".join(
        f"- {s['name']}：{s['desc'][:240]}" for s in (rec.get("skills") or [])
    )
    rel = rec.get("relations") or {}
    def rel_lines(key: str) -> str:
        return "\n".join(
            f"- {x.get('note','')[:200]}" for x in rel.get(key, [])
        )
    context = (
        f"英雄：{rec.get('hero_name')}（官方定位：{rec.get('official_role')}）\n"
        f"技能描述：\n{skills}\n\n"
        f"官方最佳搭档理由：\n{rel_lines('partner')}\n\n"
        f"官方压制理由：\n{rel_lines('counters')}\n\n"
        f"官方被压制理由：\n{rel_lines('countered_by')}\n"
    )
    return (
        "你是王者荣耀KPL级别教练。从官方技能描述与关系理由中，抽取这个英雄在"
        "【5v5职业对抗】里的机制供给(provides)和需求(requires)。\n\n"
        "【最重要的规则：稀疏与证据】\n"
        "- provides 最多列 6 项，只列技能文本或官方理由里有直接证据的项；"
        "没有直接证据的一律省略，绝不凑数。宁可只列 3 项，也不要列 10 项。\n"
        "- 每一项都要写 e=证据短语（≤18字），引用具体技能或理由；写不出证据就不要列这一项。\n"
        "- 强度 s 只用 1（核心机制，多次体现）或 0.5（次要/条件性），不要给几乎所有项都填 1。\n"
        "- 一个典型的法师最多有 爆发/消耗/控制/清线 中的 2-4 项；"
        "一个典型的射手最多有 持续输出/消耗/机动 中的 2-4 项；"
        "没有哪个英雄能同时拥有 8 项以上高强度供给。\n\n"
        f"provides 词表：{', '.join(PROVIDES)}。\n"
        f"requires 词表：{', '.join(REQUIRES)}。只填自身难以满足、必须靠队友补上的前提"
        "（如钩子开团需爆发跟进、脆皮需保护），最多 3 项，每项写 evidence_requires 证据短语。\n"
        f"vulnerable_to 词表：{', '.join(VULN)}，最多 3 项。\n"
        f"hero_id 填 {rec['hero_id']}。mechanism_note 不超过 50 字。\n\n"
        + FEWSHOT + "\n\n"
        + "注意：上面示例只是演示【格式和稀疏原则】，其数值与词条是针对钟馗的，"
        + "绝不可照抄；必须根据你的技能描述和关系理由独立判断。\n"
        + "现在输出目标英雄的 JSON，只输出 JSON：\n"
        + "---\n" + context
    )


def parse_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON in response: {text[:300]}")
    return json.loads(m.group(0))


def extract(hero_ids: list[int], *, cache_path: Path = OUT, max_tokens: int = 3000) -> dict[int, dict]:
    from llm import chat  # local module

    official = load_official()
    cached: dict[int, dict] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                cached[int(r["hero_id"])] = r
            except Exception:
                pass
    todo = [h for h in hero_ids if h not in cached and h in official]
    print(f"[affordance] {len(cached)} cached, {len(todo)} to extract", flush=True)
    for hid in todo:
        prompt = build_prompt(official[hid])
        try:
            obj = parse_json(chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0, max_tokens=max_tokens, reasoning_effort="high",
            ))
            obj["hero_id"] = hid
            obj["hero_name"] = official[hid].get("hero_name")
            # sanitize to fixed vocab; new format provides[k] = {"s":..,"e":..}
            raw_prov = obj.get("provides", {}) or {}
            clean_prov: dict[str, dict] = {}
            for k, v in raw_prov.items():
                if k not in PROVIDES:
                    continue
                if isinstance(v, dict):
                    s = float(v.get("s", 0))
                    e = str(v.get("e", ""))[:40]
                else:
                    s, e = float(v), ""
                if s >= 0.5:
                    clean_prov[k] = {"s": s, "e": e}
            obj["provides"] = clean_prov
            obj["requires"] = [x for x in (obj.get("requires") or []) if x in REQUIRES][:3]
            obj["vulnerable_to"] = [x for x in (obj.get("vulnerable_to") or []) if x in VULN][:3]
            cached[hid] = obj
            # append immediately so an interrupted run never loses completed heroes
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
            print(f"  {hid} {obj['hero_name']}: provides={list(obj['provides'])} requires={obj['requires']}", flush=True)
        except Exception as exc:
            print(f"  FAIL {hid}: {str(exc)[:150]}", flush=True)
            continue
    # de-duplicate cache file (appends may repeat across resumed runs)
    with cache_path.open("w", encoding="utf-8") as f:
        for hid in sorted(cached):
            f.write(json.dumps(cached[hid], ensure_ascii=False) + "\n")
    return {h: cached[h] for h in hero_ids if h in cached}


def load_extracted(path: Path = OUT) -> dict[int, dict]:
    out: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[int(r["hero_id"])] = r
            except Exception:
                pass
    return out


def _strength(v) -> float:
    """Accept both old scalar (0/0.5/1) and new {'s':..,'e':..} formats."""
    if isinstance(v, dict):
        return float(v.get("s", 0))
    return float(v)


def rule_requires(provides: dict) -> set[str]:
    """Derive needs from what a hero lacks (deterministic, no LLM)."""
    p = {k for k, v in provides.items() if _strength(v) >= 0.5}
    needs: set[str] = set()
    if (p & {"爆发", "持续输出"}) and not (p & {"控制", "开团"}):
        needs.add("需要控制衔接")
    if (p & {"持续输出", "消耗"}) and not (p & {"前排", "保护"}):
        needs.add("需要前排")
    if p & {"开团", "控制", "切入"} and not (p & {"爆发", "持续输出"}):
        needs.add("需要爆发补伤害")
    if p & {"切入"} and not (p & {"前排"}):
        needs.add("需要前排")
    if p & {"带线"} and not (p & {"支援", "机动"}):
        needs.add("需要支援")
    return needs


def pair_synergy(a: dict, b: dict, *, use_llm_requires: bool = True) -> float:
    """Directed complementarity: A's needs met by B + B's needs met by A."""
    def needs(x: dict) -> set[str]:
        n = set(x.get("requires", [])) if use_llm_requires else set()
        n |= rule_requires(x.get("provides", {}))
        return n

    def meet(need: str, provider: dict) -> float:
        best = 0.0
        for cap, strength in provider.get("provides", {}).items():
            if SATISFIES.get(cap) == need:
                best = max(best, _strength(strength))
        return best

    na, nb = needs(a), needs(b)
    if not na and not nb:
        return 0.0
    # average over needs from BOTH heroes; a side with no declared needs simply
    # contributes nothing (rather than being treated as perfectly satisfied).
    total = len(na) + len(nb)
    score = sum(meet(r, b) for r in na) + sum(meet(r, a) for r in nb)
    return score / total


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hero-ids", type=int, nargs="*", default=[175, 106, 525, 519, 312, 537])
    args = ap.parse_args()
    extract(args.hero_ids)
