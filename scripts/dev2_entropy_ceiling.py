"""Development point 2: how much headroom is left above Top-1 ~30%?

The project keeps asserting "Top-1 is the information ceiling, not a capacity
problem" (reports/experiment_results.md:955) without measuring the ceiling.
This script estimates it from REPEATED decisions in the historical archive.

Data
----
2901 match JSONs in the local KPL Insight archive contain ordered `bp_list`
(9959 battles).  For decision i, the state available to a coach is essentially:
league, patch (month), team pair, game number, series score, and the ordered
prefix of banned/picked heroes.  For game 1 the prefix is empty, so the state is
exactly replicated across many series -- this yields a direct empirical
estimate of the action distribution.

Two estimators, both computed inside buckets of repeated states:

1. LOO mode accuracy (lower-bound estimate of the achievable Top-1 with the
   information in the bucket): for each observation, take the mode of the other
   observations in its bucket as the prediction and check the hit.

2. Collision probability r = sum_a p_a^2 (unbiased: sum_a n_a(n_a-1) / n(n-1)).
   For any distribution over K actions with max probability M, the collision
   rate is AT LEAST M^2 + (1-M)^2/(K-1) (the rest spread uniformly minimises r).
   Therefore M <= solve(M^2 + (1-M)^2/(K-1) = r), a rigorous UPPER bound on the
   average Bayes Top-1.  Coarse buckets only make this bound looser (mixing
   increases r), so the bound is valid for the finer true states as well.

Verdict
-------
Compare the observed selector Top-1 (29.5% ban / 23.5% pick, README) with the
[lower bound, upper bound] interval.  If 29.5% is already near the upper bound,
further Top-1 work is futile; if the upper bound is ~50%, the ceiling claim is
unfounded and the remaining gap is a modelling problem.

Usage
-----
    python scripts/dev2_entropy_ceiling.py
    python scripts/dev2_entropy_ceiling.py --patch-week --min-year 2024
"""

from __future__ import annotations
import os

import argparse
import glob
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/history"
OUT_JSON = ROOT / "reports/dev2_entropy_ceiling.json"
OUT_MD = ROOT / "reports/dev2_entropy_ceiling.md"
K_HEROES = 133  # conservative (largest pool) -> loosest, safest upper bound


def upper_bound_from_collision(r: float, k: int = K_HEROES) -> float:
    """Solve M^2 + (1-M)^2/(k-1) = r for the larger root."""
    if r <= 1.0 / k:
        return 1.0 / k
    disc = 1.0 - k + r * k * (k - 1)
    if disc < 0:
        return 1.0 / k
    return (1.0 + math.sqrt(disc)) / k


def load_records(args) -> dict[str, list[tuple[tuple, int, str]]]:
    files = [f for f in glob.glob(str(HISTORY / "**" / "*.json"), recursive=True)
             if "matches" in f]
    buckets: dict[str, dict[tuple, list[int]]] = defaultdict(lambda: defaultdict(list))
    n_battles = 0
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        m = d.get("match", {})
        mid = str(m.get("match_id", ""))
        if args.min_year and (int(mid[:4]) if mid[:4].isdigit() else 0) < args.min_year:
            continue
        league = str(m.get("league_id", ""))
        date = str(m.get("start_time", ""))[:10]
        patch = date[:7] if not args.patch_week else date[:7] + f"_w{(int(date[8:10]) - 1) // 7}"
        t1 = str(m.get("camp1", {}).get("team_id", ""))
        t2 = str(m.get("camp2", {}).get("team_id", ""))
        score = [0, 0]
        for b in d.get("battles", []):
            bp = b.get("bp_list", [])
            if not bp:
                continue
            n_battles += 1
            seq = int(b.get("battle_seq", 0))
            score_before = tuple(score)
            prefix: list[int] = []
            for step in bp:
                camp = int(step.get("camp", 1))
                is_pick = int(step.get("is_ban_or_pick", 0))
                hero = int(step.get("hero_id", 0))
                phase = "pick" if is_pick else "ban"
                pref = tuple(prefix)
                # progressively coarser state definitions
                common = (league, patch, seq, score_before, len(prefix))
                with_teams = common + (t1, t2)
                with_prefix = with_teams + (pref,)
                buckets["exact"][with_prefix].append(hero)
                buckets["teams"][with_teams].append(hero)
                buckets["coarse"][common].append(hero)
                buckets["by_step"][common].append(hero)
                buckets["by_step_teams"][with_teams].append(hero)
                if seq == 1 and len(prefix) == 0:
                    # first decision of game 1: no prior heroes at all
                    buckets["game1_first"][common + (t1, t2)].append(hero)
                    buckets["game1_first_noteams"][common].append(hero)
                prefix.append(hero)
            wc = int(b.get("win_camp", 0))
            if wc in (1, 2):
                score[wc - 1] += 1
    return {k: dict(v) for k, v in buckets.items()}, n_battles


def estimate(buckets: dict[tuple, list[int]], min_n: int = 3) -> dict:
    n_cov = 0
    hits = 0
    coll_num = 0.0
    coll_den = 0.0
    entropies = []
    plug_max = []
    for key, acts in buckets.items():
        n = len(acts)
        if n < min_n:
            continue
        counts = Counter(acts)
        # LOO mode accuracy
        for a in acts:
            other = counts.copy()
            other[a] -= 1
            if other[a] == 0:
                del other[a]
            mode = max(other, key=other.get)
            hits += int(mode == a)
        n_cov += n
        # unbiased collision rate for this bucket
        num = sum(c * (c - 1) for c in counts.values())
        den = n * (n - 1)
        coll_num += num
        coll_den += den
        # plug-in entropy / max (bias noted in the report)
        probs = [c / n for c in counts.values()]
        entropies.append(-sum(x * math.log(x) for x in probs))
        plug_max.append(max(probs))
    r = coll_num / coll_den if coll_den else 0.0
    return {
        "buckets_used": sum(1 for a in buckets.values() if len(a) >= min_n),
        "observations_covered": n_cov,
        "loo_mode_accuracy": (hits / n_cov) if n_cov else 0.0,
        "collision_r": r,
        "upper_bound_bayes_top1": upper_bound_from_collision(r),
        "mean_plugin_entropy_nats": (sum(entropies) / len(entropies)) if entropies else 0.0,
        "mean_plugin_max_p": (sum(plug_max) / len(plug_max)) if plug_max else 0.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch-week", action="store_true")
    ap.add_argument("--min-year", type=int, default=0)
    ap.add_argument("--min-n", type=int, default=3)
    args = ap.parse_args()

    buckets, n_battles = load_records(args)
    print(f"battles with bp_list: {n_battles}; "
          f"decisions: {sum(len(v) for v in buckets['coarse'].values())}")
    results = {}
    for name, b in buckets.items():
        results[name] = estimate(b, args.min_n)
        r = results[name]
        print(f"\n[{name}] buckets={r['buckets_used']} covered={r['observations_covered']} "
              f"({r['observations_covered']/max(1,sum(len(v) for v in b.values())):.1%})")
        print(f"  LOO-mode Top-1 (lower bound) = {r['loo_mode_accuracy']:.4f}")
        print(f"  collision r = {r['collision_r']:.4f}  ->  Bayes Top-1 upper bound "
              f"= {r['upper_bound_bayes_top1']:.4f}")
        print(f"  plug-in entropy = {r['mean_plugin_entropy_nats']:.3f} nats, "
              f"plug-in max p = {r['mean_plugin_max_p']:.4f}")

    # Per-step estimates (step = decision index within the game); the key's last
    # element is the step length, so we can slice buckets without re-parsing.
    per_step = {}
    for step in (0, 1, 2, 3, 4, 5, 8, 9):
        sub = {k: v for k, v in buckets["by_step"].items() if k[-1] == step}
        if sub:
            per_step[step] = estimate(sub, args.min_n)
    print("\n=== per-step (no team identity) ===")
    for step, r in per_step.items():
        print(f"  step {step}: covered={r['observations_covered']:6d}  "
              f"LOO={r['loo_mode_accuracy']:.4f}  upper={r['upper_bound_bayes_top1']:.4f}")
    results["by_step"] = {str(k): v for k, v in per_step.items()}

    # headline: first ban (step 0) across all games, plus game-1-only replication.
    # The aggregate `coarse` bucket mixes steps whose candidate sets differ,
    # so its bound is not comparable to a Top-1 on a single phase.
    s0 = per_step.get(0, {})
    g1 = results.get("game1_first_noteams", {})
    lo, hi = s0.get("loo_mode_accuracy", 0), s0.get("upper_bound_bayes_top1", 1)
    g1lo = g1.get("loo_mode_accuracy", 0)
    observed = 0.295
    if observed >= hi:
        verdict = "AT CEILING (observed Top-1 >= upper bound)"
    elif observed <= g1lo:
        verdict = (f"HEADROOM: observed {observed:.1%} is below the game-1 "
                   f"replication lower bound {g1lo:.1%}")
    else:
        verdict = (f"HEADROOM UP TO {hi:.1%} (observed {observed:.1%} inside "
                   f"step-0 band [{lo:.1%},{hi:.1%}]; game-1 lower bound {g1lo:.1%})")
    print(f"\nverdict: {verdict}")

    payload = {"args": vars(args), "n_battles": n_battles,
               "n_decisions": sum(len(v) for v in buckets["coarse"].values()),
               "results": results, "observed_selector_ban_top1": observed,
               "verdict": verdict}
    out_json = OUT_JSON.with_name(OUT_JSON.stem + ("_weekly" if args.patch_week else "") +
                                  (f"_from{args.min_year}" if args.min_year else "") + ".json")
    out_md = OUT_MD.with_name(OUT_MD.stem + ("_weekly" if args.patch_week else "") +
                              (f"_from{args.min_year}" if args.min_year else "") + ".md")
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    lines = [
        "# 发展 2：教练决策的条件熵上限",
        "",
        f"数据：{n_battles} 局带顺序 bp_list 的比赛，"
        f"{payload['n_decisions']} 个 BP 决策；"
        f"patch = {'周' if args.patch_week else '月'}，min bucket n = {args.min_n}。",
        "",
        "| 状态口径 | 桶数 | 覆盖决策 | LOO-mode Top-1（下界） | 碰撞率 r | Bayes Top-1 上界 | 平均 plug-in 熵(nats) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results.items():
        if name == "by_step":
            continue
        lines.append(f"| {name} | {r['buckets_used']} | {r['observations_covered']} | "
                     f"{r['loo_mode_accuracy']:.4f} | {r['collision_r']:.4f} | "
                     f"{r['upper_bound_bayes_top1']:.4f} | "
                     f"{r['mean_plugin_entropy_nats']:.3f} |")
    lines += [
        "",
        "## 按决策步（不含队伍身份）",
        "",
        "| step | 覆盖决策 | LOO-mode Top-1 | Bayes 上界 |",
        "|---:|---:|---:|---:|",
    ]
    for step, r in per_step.items():
        lines.append(f"| {step} | {r['observations_covered']} | "
                     f"{r['loo_mode_accuracy']:.4f} | {r['upper_bound_bayes_top1']:.4f} |")
    lines += [
        "",
        f"对照：部署版 selector 的 ban Top-1 = 29.5%（README）。",
        "",
        f"**判定：{verdict}**",
        "",
        "方法注：LOO-mode 是「用桶内信息能达到的 Top-1」的无偏近似（下界）；"
        "碰撞率上界来自 r ≥ M²+(1−M)²/(K−1)，K=133 取最大池使上界更松、更安全；"
        "粗桶混合只会抬高 r，因此上界对更细的真实状态依然成立。",
        "",
        f"复现：`python scripts/dev2_entropy_ceiling.py"
        f"{' --patch-week' if args.patch_week else ''}"
        f"{f' --min-year {args.min_year}' if args.min_year else ''}`",
    ]
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
