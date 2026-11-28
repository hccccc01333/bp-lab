"""What does the agent NOT learn in late BP hands and later games?

For every BO7 decision we compare the coach's actual hero against the agent's
top-8 candidates, on relationship dimensions the plain window-prior agent
ignores.  Uses the FULL Tianyuan relation table (81k rows, 134 heroes,
synergy_index / advantage_index), not the camp sample (whose duo/trio weights
are all NaN).

Dimensions:
  1. ROLE-GAP FILL: does actual fill a role missing from own picks?
  2. SYNERGY: sum of synergy_index(actual, own_picks) vs agent candidates
  3. COUNTER: sum of advantage_index(actual, enemy_picks) vs agent candidates

Split by early(<=2) vs late hands, g1 vs g2-6.  Also report how often the
actual hero's synergy/counter score ranks ABOVE all agent candidates.

Outputs: reports/late_hands_relations.{json,md,csv}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def main() -> None:
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    name2id = dict(zip(heroes.hero_name, heroes.hero_id))
    role = dict(zip(heroes.hero_id, heroes.role))

    t = pd.read_csv(ROOT / "data/processed/tianyuan/2026-11-19/relations.csv")
    syn = {}
    cnt = {}
    for r in t.itertuples(index=False):
        a, b = int(r.hero_id), int(r.other_hero_id)
        if r.relation == "good_synergies" and pd.notna(r.synergy_index):
            syn[(a, b)] = float(r.synergy_index)
        elif r.relation == "counters" and pd.notna(r.advantage_index):
            cnt[(a, b)] = float(r.advantage_index)

    states = json.loads((REPORTS / "bo7_blind_states_oos.json").read_text(encoding="utf-8"))
    agent = json.loads((REPORTS / "bo7_blind_ours_raw_oos.json").read_text(encoding="utf-8"))
    atop = {}
    for s in agent:
        for g in s["games"]:
            for r in g["rows"]:
                atop[(s["match_id"], g["game"], r["step"])] = r.get("top") or []

    def role_gap(hero_id, own):
        if role.get(hero_id, "unknown") == "unknown":
            return np.nan
        own_roles = {role.get(p) for p in own} - {"unknown"}
        return int(role[hero_id] not in own_roles)

    def relscore(hid, own, enemy):
        s = sum(syn.get((hid, int(o)), 0.0) for o in own)
        c = sum(cnt.get((hid, int(e)), 0.0) for e in enemy)
        return s, c

    rows = []
    for s in states:
        mid = s["match_id"]
        for g in s["games"]:
            game = g["game"]
            for r in g["rows"]:
                step = r["step"]
                actual = r.get("actual")
                top = atop.get((mid, game, step), [])
                if not actual or not top:
                    continue
                aid = name2id.get(actual)
                bp, rp = r.get("_blue_picks") or [], r.get("_red_picks") or []
                own = bp if r.get("side") == "blue" else rp
                enemy = rp if r.get("side") == "blue" else bp
                is_ban = r.get("type") == "ban"
                ag = role_gap(aid, own) if aid and not is_ban else np.nan
                asy, acn = relscore(aid, own, enemy) if aid else (np.nan, np.nan)
                tids = [x for x in (name2id.get(t) for t in top) if x is not None]
                tg = [x for x in (role_gap(x, own) for x in tids) if not np.isnan(x)] if not is_ban else []
                trs = [relscore(x, own, enemy) for x in tids]
                tsyn = [x[0] for x in trs]; tcnt = [x[1] for x in trs]
                # rank of actual's synergy/counter among top+actual
                allsyn = tsyn + ([asy] if pd.notna(asy) else [])
                allcnt = tcnt + ([acn] if pd.notna(acn) else [])
                rows.append({
                    "match_id": mid, "game": game, "step": step,
                    "phase": "ban" if is_ban else "pick",
                    "actual": actual, "in_top3": int(actual in top[:3]),
                    "actual_role_gap": ag,
                    "top_mean_role_gap": float(np.mean(tg)) if tg else np.nan,
                    "actual_syn": asy, "top_mean_syn": float(np.mean(tsyn)),
                    "actual_cnt": acn, "top_mean_cnt": float(np.mean(tcnt)),
                    "syn_rank_top": int(np.sum(np.array(allsyn) > asy)) if pd.notna(asy) else np.nan,
                    "cnt_rank_top": int(np.sum(np.array(allcnt) > acn)) if pd.notna(acn) else np.nan,
                    "n_top": len(tids),
                })
    df = pd.DataFrame(rows)
    df["hand_no"] = df.groupby(["match_id", "game", "phase"]).cumcount() + 1
    df["early_late"] = np.where(df.hand_no <= 2, "early", "late")
    df["game_grp"] = np.where(df.game == 1, "g1", "g2-6")

    lines = ["# 后期手 / 后续局：教练选了什么 agent 没学到的关系", "",
             f"> {len(df)} 决策 / 8 BO7 系列赛（纯 OOS）。关系来自天元之翼 2026-11-19 全量表",
             f"（synergy_index {len(syn):,} 对、advantage_index {len(cnt):,} 对）。指标是与教练动作一致率，非胜率。", "",
             "## 1. 命中率：早期 vs 后期手，首局 vs 后续局", "",
             "| 分层 | n | Top-3 命中率 |", "|---|---:|---:|"]
    for (gg, el), sub in df.groupby(["game_grp", "early_late"]):
        lines.append(f"| {gg} / {el} | {len(sub)} | {sub.in_top3.mean():.3f} |")

    lines += ["", "## 2. 关系差（actual − agent 候选均值），正=教练更看重", "",
              "> 注意：early 手己方还没有已选英雄，synergy 逐对求和天然为 0，",
              "> 其「搭配差=0 / 排第0」是空集假象，不代表能力差异。只看 late 行。", "",
              "| 分层 | n | 补位差 | 搭配(synergy)差 | 克制(counter)差 |", "|---|---:|---:|---:|---:|"]
    for (gg, el), sub in df.groupby(["game_grp", "early_late"]):
        syn_diff = sub.actual_syn - sub.top_mean_syn
        cnt_diff = sub.actual_cnt - sub.top_mean_cnt
        rg = sub.actual_role_gap - sub.top_mean_role_gap
        lines.append(f"| {gg} / {el} | {len(sub)} | {rg.mean():+.3f} | {syn_diff.mean():+.3f} | {cnt_diff.mean():+.3f} |")

    lines += ["", "## 3. 教练选择的关系分，是否高于所有 agent 候选？", "",
              "> actual_syn_rank_top = 有多少 agent 候选的关系分严格高于 actual。0 表示 actual 最高。", ""]
    for (gg, el), sub in df.groupby(["game_grp", "early_late"]):
        for col, name in [("syn_rank_top", "搭配"), ("cnt_rank_top", "克制")]:
            v = sub[col].dropna()
            if len(v):
                lines.append(f"- {gg}/{el} {name}: actual 排第 {v.mean():.2f}（0=最高），高于所有候选的比例 {(v==0).mean():.3f}，n={len(v)}")

    lines += ["", "## 边界", "",
              "- 关系分用全历史天元之翼大盘，非赛事专属，可能含版本噪声；",
              "- synergy/counter 分是与己方已选/敌方已选的**逐对求和**，忽略位置可行性；",
              "- 只 8 个系列赛、后期手样本多但独立大场少，结论为描述性。", ""]

    (REPORTS / "late_hands_relations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(REPORTS / "late_hands_relations.csv", index=False, encoding="utf-8-sig")
    (REPORTS / "late_hands_relations.json").write_text(
        json.dumps({"n": int(len(df)), "layers": {f"{gg}_{el}": {"n": int(len(sub)), "hit3": float(sub.in_top3.mean())}
                                                  for (gg, el), sub in df.groupby(["game_grp", "early_late"])}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
