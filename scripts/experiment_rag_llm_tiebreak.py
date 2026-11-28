r"""预注册实验：RAG+LLM 语义 tie-break 在 selector 高熵决策上是否提升一致率。

协议：docs/prereg_rag_llm_tiebreak.md（结果前写定，含一处参照物修订记录）。
复用部署 serve 路径（SeqBlendRuntime + SelectorAssist.topk，与 forward_nov.py 同法）
对 bo7_blind_states_oos.json 的 880 决策打分，只做 pick 主判定。

三臂（仅高熵层、仅 {Top-1,Top-2} 二选一）：
  S0 = selector Top-1
  S1 = RAG+LLM 语义 tie-break（知识卡，二选一，解析失败回退 S0）
  S2 = 固定种子随机二选一安慰剂

指标：高熵层 Top-1 一致率；Δ1=S1-S0、Δ2=S1-S2；按 match 聚类 bootstrap 2000。

用法：
  .venv_llm\Scripts\python.exe scripts/experiment_rag_llm_tiebreak.py --phase pick --max-llm 120
产物：reports/rag_llm_tiebreak_results.json / .md
"""
from __future__ import annotations
import argparse, json, os, sys
from pathlib import Path
import numpy as np, torch, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from kplbp.env.draft import DraftState, HeroTable, apply_meta_override
from kplbp.paths import HEROES_PARQUET
from kplbp.rl.policy import DraftPolicy
from kplbp.rl.seq_policy import SeqDraftPolicy
from kplbp.rl.seq_runtime import SeqBlendRuntime
from kplbp.rl.selector_runtime import BLEND_W, load_selector_assist
from kplbp.knowledge import DesignIntentKnowledge
from kplbp.knowledge_agent import decide
from evaluate_camp_relation_prior import load_relation_matrices
import train_bc_seq as seq

STATES = "reports/bo7_blind_states_oos.json"
KB = "data/kb/hero_relation_decision_priors_v1.jsonl"
CACHE = Path("_scratch/cache/rag_llm_tiebreak_llm_cache.json")
CACHE.parent.mkdir(parents=True, exist_ok=True)
HIGH_Q = 0.25  # margin 最小的 25% 为高熵（结果前固定）


def build_runtime():
    torch.set_num_threads(1)
    md = ROOT / "runs/agent_kpl_v12_patch"
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(int(h) for h in json.loads(
        (ROOT / "data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"])
    table = HeroTable.from_frame(heroes, hero_ids)
    apply_meta_override(table, md / "hero_meta.npz")
    n2i = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    id2n = {v: k for k, v in n2i.items()}
    rt = SeqBlendRuntime(ppo=DraftPolicy.load(md / "policy_ppo.pt"),
                         seq=SeqDraftPolicy.load(md / "policy_seq.pt"),
                         seq2=SeqDraftPolicy.load(md / "policy_seq_s43.pt"),
                         table=table, seq_weights=BLEND_W, temperature=1.0)
    counter, duo, trio, _ = load_relation_matrices(
        ROOT / "data/processed/camp_hero_relations_ui.jsonl", table.hero_ids, n2i)
    rel_ids = tuple(int(h) for h in table.hero_ids)
    rt.set_relation_prior(counter=counter, duo=duo, trio=trio, hero_ids=rel_ids,
                          alpha_pick=0.0, alpha_ban=0.0, w_duo_pick=0.5, w_duo_ban=1.0)
    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    rt.set_meta_prior(dates=tuple(str(x) for x in meta["dates"].tolist()), matrix=meta["prior"],
                      hero_ids=tuple(int(x) for x in meta["hero_ids"].tolist()), alpha=0.40)
    raw = ROOT / "_scratch/cache/empty_raw_games.jsonl"
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        raw.write_text("", encoding="utf-8")
    _ln, _vb, pool, _fm = seq.build_player_context(raw, table, "2026-07-01")
    rt.player_pool = torch.as_tensor(pool, dtype=torch.float32)
    rt.blue_ids = torch.zeros(5, dtype=torch.long); rt.blue_roles = torch.zeros(5, dtype=torch.long)
    rt.red_ids = torch.zeros(5, dtype=torch.long); rt.red_roles = torch.zeros(5, dtype=torch.long)
    assists = {}
    for phase, path in (("ban", "runs/selector_v29_ens_ban.pt"),
                        ("pick", "runs/selector_v29np_ens_pick.pt")):
        assists[phase] = load_selector_assist(
            base=rt,
            v9_paths=[ROOT / "runs/bc_seq_v9a42" / "policy_seq.pt",
                      ROOT / "runs/bc_seq_v9a43" / "policy_seq.pt"],
            selector_path=ROOT / path, counter=counter, duo=duo, rel_hero_ids=rel_ids,
            ranked_meta_path=ROOT / "data/processed/camp_ranked_meta.npz")
    return rt, table, assists, id2n


def collect(phase_want: str, rt, table, assists):
    series = json.loads((ROOT / STATES).read_text(encoding="utf-8"))
    recs = []
    for m in series:
        for g in m["games"]:
            for st in g["rows"]:
                if st.get("_blind"):
                    continue
                if st["type"] != phase_want:
                    continue
                state = DraftState(hero_table=table, rules_ban_count=5, fearless=True,
                    sequence_template="kpl", bo=7, game_index=g["game"],
                    series_score_blue=st["_score"][0], series_score_red=st["_score"][1],
                    blue_used=set(st["_blue_used"]), red_used=set(st["_red_used"]))
                state.step = int(st["step"])
                state.blue_picks = list(st["_blue_picks"]); state.red_picks = list(st["_red_picks"])
                state.blue_bans = list(st["_blue_bans"]); state.red_bans = list(st["_red_bans"])
                rt.current_date = "2026-10-20"
                try:
                    o = assists[phase_want].topk(state, k=8)
                    sel = o.get("selector") or []
                except Exception as ex:
                    print("  score ERR", repr(ex)[:120], flush=True)
                    continue
                if len(sel) < 2:
                    continue
                actual = st["actual"]
                names = [x["hero"] for x in sel]
                if actual not in names[:8]:
                    # coach action outside the scored shortlist -> cannot tie-break;
                    # S0 still defined by argmax, but arm comparison needs actual in {t1,t2}
                    pass
                sc = np.array([x["score"] for x in sel], float)
                e = np.exp(sc - sc.max()); p = e / e.sum()
                recs.append({
                    "match": m["match_id"], "game": g["game"], "step": st["step"],
                    "t1": sel[0]["hero_id"], "t2": sel[1]["hero_id"],
                    "t1n": sel[0]["hero"], "t2n": sel[1]["hero"],
                    "margin": float(p[0] - p[1]),
                    "actual": actual, "actual_id": n2i_global.get(actual),
                    "own_picks": list(st["_blue_picks"]) if st["side"] == "blue" else list(st["_red_picks"]),
                    "enemy_picks": list(st["_red_picks"]) if st["side"] == "blue" else list(st["_blue_picks"]),
                    "side": st["side"], "type": st["type"],
                })
    return recs


def cluster_boot_delta(groups, base_key, arm_key, n_boot=2000, seed=0):
    """groups: list of list of per-decision dicts (one list per match)."""
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        b = a = 0.0; nb = 0
        for gi in pick:
            for d in groups[gi]:
                nb += 1
                b += d[base_key]; a += d[arm_key]
        if nb:
            diffs.append((a - b) / nb)
    diffs = np.asarray(diffs)
    return {"delta": float(np.mean([d[arm_key]-d[base_key] for g in groups for d in g])/
                           max(1,sum(len(g) for g in groups))),
            "ci95": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="pick", choices=["ban", "pick"])
    ap.add_argument("--max-llm", type=int, default=120)
    args = ap.parse_args()

    rt, table, assists, id2n = build_runtime()
    global n2i_global
    n2i_global = {v: k for k, v in id2n.items()}
    heroes = pd.read_parquet(HEROES_PARQUET)
    names = dict(zip(heroes["hero_id"].astype(int), heroes["hero_name"].astype(str)))
    kb = DesignIntentKnowledge(names=names)

    recs = collect(args.phase, rt, table, assists)
    print(f"[collect] phase={args.phase} n={len(recs)}", flush=True)
    if not recs:
        print("no decisions; abort"); return

    # sanity: overall Top-3 of selector argmax-on-shortlist (relative to full shortlist membership)
    s0_all = [int(r["actual_id"] == r["t1"]) for r in recs]
    print(f"[sanity] argmax(shortlist) top1={np.mean(s0_all):.4f}", flush=True)

    # high-entropy layer: smallest `margin` bottom 25%
    order = sorted(range(len(recs)), key=lambda i: recs[i]["margin"])
    n_hi = max(1, int(len(order) * HIGH_Q))
    hi_idx = set(order[:n_hi])
    hi = [recs[i] for i in sorted(hi_idx)]
    print(f"[strat] high-entropy n={len(hi)} margin<= {hi[-1]['margin']:.4f}", flush=True)

    # S2 random placebo (seeded), S0 baseline
    rng = np.random.default_rng(20261120)
    for r in hi:
        r["s0"] = 1 if r["actual_id"] == r["t1"] else 0
        choice = r["t1"] if rng.random() < 0.5 else r["t2"]
        r["s2"] = 1 if r["actual_id"] == choice else 0
        r["s1"] = r["s0"]  # default = fallback

    # S1: LLM tie-break, incremental cache keyed by (t1,t2,side,own,enemy)
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    n_llm = 0
    for r in hi:
        key = f"{r['t1']}|{r['t2']}|{r['side']}|{','.join(map(str,r['own_picks']))}|{','.join(map(str,r['enemy_picks']))}"
        if key in cache:
            picked = cache[key]
        elif n_llm < args.max_llm:
            class St:
                current_side = r["side"]; current_action = "pick" if r["type"] == "pick" else "ban"
                def picks(self, side):
                    return r["own_picks"] if side == self.current_side else r["enemy_picks"]
            try:
                ans = decide(St(), [(r["t1"], 1.0), (r["t2"], 0.0)], kb)
                picked = int(ans.get("hero_id"))
                if picked not in (r["t1"], r["t2"]):
                    picked = r["t1"]
            except Exception as ex:
                print("  llm ERR", repr(ex)[:100], flush=True)
                picked = r["t1"]
            cache[key] = picked; n_llm += 1
            if n_llm % 20 == 0:
                CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
                print(f"  [llm] {n_llm}/{args.max_llm}", flush=True)
        else:
            picked = cache.get(key, r["t1"])
        r["s1"] = 1 if r["actual_id"] == picked else 0
    CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    # group by match for cluster bootstrap
    groups = {}
    for r in hi:
        groups.setdefault(r["match"], []).append(r)
    glist = list(groups.values())
    d1 = cluster_boot_delta(glist, "s0", "s1", seed=1)
    d2 = cluster_boot_delta(glist, "s2", "s1", seed=2)
    acc0 = float(np.mean([r["s0"] for r in hi]))
    acc1 = float(np.mean([r["s1"] for r in hi]))
    acc2 = float(np.mean([r["s2"] for r in hi]))

    pos = (d1["delta"] > 0 and d1["ci95"][0] > 0 and d2["delta"] > 0 and d2["ci95"][0] > 0)
    verdict = "POSITIVE" if pos else "NO_POSITIVE"
    result = {
        "protocol": "docs/prereg_rag_llm_tiebreak.md",
        "phase": args.phase, "n_high_entropy": len(hi), "n_matches": len(glist),
        "high_q": HIGH_Q, "max_llm": args.max_llm, "llm_calls_this_run": n_llm,
        "scorer": "deployed serve path (SeqBlendRuntime+SelectorAssist.topk)",
        "acc": {"S0_selector": acc0, "S1_rag_llm": acc1, "S2_random_placebo": acc2},
        "delta1_S1_minus_S0": d1, "delta2_S1_minus_S2": d2,
        "verdict": verdict,
        "decision_rule": "POSITIVE iff Δ1>0 & CI lo>0 AND Δ2>0 & CI lo>0; else NO_POSITIVE (close line)",
    }
    out_json = ROOT / "reports/rag_llm_tiebreak_results.json"
    out_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# RAG+LLM tie-break 结果（pick 主判定）", "",
        f"- 协议：`docs/prereg_rag_llm_tiebreak.md`",
        f"- 高熵层：n={len(hi)}（margin 最小 {int(HIGH_Q*100)}%），{len(glist)} 个大场",
        f"- 打分口径：部署 serve 路径（与盲测 OOS 同法，Top-3≈35%）",
        "", "| 臂 | 与教练动作 Top-1 一致率 |", "|---|---:|",
        f"| S0 selector Top-1 | {acc0:.4f} |",
        f"| S1 RAG+LLM 语义 tie-break | {acc1:.4f} |",
        f"| S2 随机二选一安慰剂 | {acc2:.4f} |", "",
        f"- Δ1 = S1−S0 = {d1['delta']:+.4f} CI95 [{d1['ci95'][0]:+.4f}, {d1['ci95'][1]:+.4f}]",
        f"- Δ2 = S1−S2 = {d2['delta']:+.4f} CI95 [{d2['ci95'][0]:+.4f}, {d2['ci95'][1]:+.4f}]",
        f"- **判定：{verdict}**",
        "", "> 一致率≠胜率。NO_POSITIVE 即按预注册关闭该检验线，不进入部署。",
    ]
    (ROOT / "reports/rag_llm_tiebreak_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
