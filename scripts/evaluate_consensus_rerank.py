"""Pre-registered: rerank agent top-8 with expert-consensus scoring.

See docs/prereg_expert_consensus_rerank.md. Weights fixed before running.
"""
import json, glob, collections, math
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = "D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统"
W_COMBO, W_STRENGTH, W_GAP, W_ANTI = 2.0, 1.0, 1.5, -2.0
B, SEED = 5000, 2026


def build_cooccur():
    pairs = collections.Counter()
    freq = collections.Counter()
    for f in glob.glob(BASE + "/data/history/2026*/matches/*.json"):
        try:
            for b in json.load(open(f, encoding="utf-8")).get("battles", []):
                camps = collections.defaultdict(set)
                for p in b.get("battle_player_list", []):
                    camps[p["camp"]].add(p["hero_name"])
                    freq[p["hero_name"]] += 1
                for hs in camps.values():
                    for a in hs:
                        for c in hs:
                            if a != c:
                                pairs[(a, c)] += 1
        except Exception:
            pass
    return pairs, freq


def main():
    pairs, freq = build_cooccur()
    maxf = max(freq.values()) if freq else 1
    h = pd.read_parquet("data/processed/heroes.parquet")
    role = dict(zip(h.hero_name, h.role))
    role = {k: (v if v and v != "unknown" else "?") for k, v in role.items()}

    # best partner per hero (for anti-possession)
    best_partner = {}
    for (a, c), n in pairs.items():
        if a not in best_partner or n > best_partner[a][1]:
            best_partner[a] = (c, n)

    d = json.load(open("docs/demo/demo_data.json", encoding="utf-8"))
    rows = []
    for s in d["series"]:
        for g in s["games"]:
            for r in g["rows"]:
                if r["type"] != "pick" or not r.get("top"):
                    continue
                side = r["side"]
                own = [role.get(x, "?") for x in (r["myPicks"] or [])]
                enemy = r["enemyPicks"] or []
                cand = r["top"][:8]
                actual = r["actual"]

                def score(hero):
                    # combo: max co-occurrence with own picked heroes
                    combo = max([pairs.get((hero, p), 0) for p in (r["myPicks"] or [])] or [0])
                    combo_n = math.log1p(combo) / math.log1p(300)  # normalize ~300 cooccur
                    strength = freq.get(hero, 0) / maxf
                    hr = role.get(hero, "?")
                    gap = 0.0
                    if hr != "?":
                        if hr in own:
                            gap = -1.0  # duplicate role
                        else:
                            gap = 1.0  # fills new role
                    anti = 0.0
                    for e in enemy:
                        if best_partner.get(e, ("", 0))[0] == hero:
                            anti = 1.0
                            break
                    return W_COMBO * combo_n + W_STRENGTH * strength + W_GAP * gap + W_ANTI * anti

                ranked = sorted(cand, key=lambda x: (-score(x), cand.index(x)))
                rows.append({
                    "series": s["match_id"], "actual": actual,
                    "orig_top": r["top"][:3], "new_top": ranked[:3],
                    "orig_top1": r["top"][0], "new_top1": ranked[0],
                    "orig_top5": r["top"][:5], "new_top5": ranked[:5],
                })

    df = pd.DataFrame(rows)
    print(f"decisions: {len(df)} / series {df.series.nunique()}")

    def hit(top):
        return df.apply(lambda x: int(x["actual"] in x[top]), axis=1)

    h3o, h3n = hit("orig_top"), hit("new_top")
    h1o, h1n = hit("orig_top1"), hit("new_top1")
    h5o, h5n = hit("orig_top5"), hit("new_top5")
    print(f"Top3: {h3o.mean():.4f} -> {h3n.mean():.4f}  Δ={h3n.mean()-h3o.mean():+.4f}")
    print(f"Top1: {h1o.mean():.4f} -> {h1n.mean():.4f}  Δ={h1n.mean()-h1o.mean():+.4f}")
    print(f"Top5: {h5o.mean():.4f} -> {h5n.mean():.4f}  Δ={h5n.mean()-h5o.mean():+.4f}")

    # cluster bootstrap on ΔTop3
    rng = np.random.default_rng(SEED)
    cs = df.series.unique()
    deltas = []
    for _ in range(B):
        pick = rng.choice(cs, len(cs), replace=True)
        idx = np.concatenate([np.where(df.series.values == c)[0] for c in pick])
        deltas.append(h3n.values[idx].mean() - h3o.values[idx].mean())
    lo, hi = np.percentile(deltas, 2.5), np.percentile(deltas, 97.5)
    print(f"ΔTop3 95% CI [{lo:+.4f}, {hi:+.4f}]  pass={lo>0}")

    out = {
        "n": len(df), "n_series": int(df.series.nunique()),
        "top3_before": float(h3o.mean()), "top3_after": float(h3n.mean()),
        "delta_top3": float(h3n.mean() - h3o.mean()), "ci95": [float(lo), float(hi)],
        "delta_top1": float(h1n.mean() - h1o.mean()),
        "delta_top5": float(h5n.mean() - h5o.mean()),
        "pass": bool(lo > 0),
    }
    json.dump(out, open("reports/consensus_rerank.json", "w"), indent=2)
    print("VERDICT:", "规则重排有效" if out["pass"] else "规则重排无效")


if __name__ == "__main__":
    main()
