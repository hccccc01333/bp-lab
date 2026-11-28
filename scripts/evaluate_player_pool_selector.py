"""Player hero-pool as a selector feature (preregistered).

Pre-registration: docs/prereg_player_pool_selector.md (written before running).

A/B test: control vs +player_pool feature, sharing arch/loss/seeds/data split.
Feature (per candidate hero c):
  own_pool_strength(c) = max as-of appearances of c among own team's players
  opp_pool_strength(c) = max as-of appearances of c among opponent team's players
As-of = strictly before the decision date, from real KPL battle_player_list /
players.csv (external project dir). Ban = H1, pick = H2 (both reported).

Linkage (verified): di -> series_ids(match_id)+game_nos+sides;
side0=camp1(blue), side1=camp2(red); camp->team_id via KPL match/battle files;
team_id -> player appearances via players.csv.

Reuses marginal_gain_selector framework (v27 loaders/rankers, v32 build_rows,
series_level_ci paired cluster bootstrap). Outputs reports/player_pool_a1.{json,md}
"""
from __future__ import annotations
import os
import argparse, json, sys, bisect
from collections import defaultdict
from pathlib import Path

import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_selector_v27 as v27  # noqa
import evaluate_selector_v31_capabilities as v31  # noqa
import evaluate_selector_v32_phase as v32  # noqa
from series_level_ci import paired_cluster_delta  # noqa

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
KPL_BASE = Path("D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统")
PLAYERS_CSV = KPL_BASE / "data/processed/players.csv"


def build_match_team_map():
    """match_id -> (team_id_camp1, team_id_camp2) at MATCH level."""
    mt = {}
    for f in (KPL_BASE / "data/history").glob("*/matches/*.json"):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))["match"]
            mt[str(m["match_id"])] = (str(m["camp1"]["team_id"]), str(m["camp2"]["team_id"]))
        except Exception:
            pass
    return mt


def build_player_appearance_index():
    """(team_id, hero_id, date) -> count of appearances by that team on that date.

    Actually we need per-team hero appearance counts as-of date. Build:
      team -> sorted list of (date, hero_id, count_on_date)
    then as-of query aggregates counts for d' < date.
    """
    df = pd.read_csv(PLAYERS_CSV)
    df = df[df.date.astype(str).str[:4] == "2026"].copy()
    df["team"] = df["team_id"].astype(str)
    df["date"] = df["date"].astype(str).str[:10]
    # count per (team, date, hero)
    tdh = df.groupby(["team", "date", "hero_id"]).size().rename("n").reset_index()
    idx = defaultdict(list)  # team -> [(date, hero_id, n)]
    for r in tdh.itertuples(index=False):
        idx[r.team].append((str(r.date), int(r.hero_id), int(r.n)))
    for team in idx:
        idx[team].sort()
    return idx


def pool_strength(idx, team, date, hero):
    """max as-of appearances of hero among team's players (strictly before date)."""
    hist = idx.get(str(team), [])
    total = 0
    for d, h, n in hist:
        if d >= date:
            break
        if h == hero:
            total += n
    return total


def add_player_pool(rows, data, mt, idx):
    """Append 2 features per candidate: own_pool_strength, opp_pool_strength."""
    dates = data.get("dates")
    sides = data.get("sides")
    sids = data.get("series_ids")
    out = []
    for r in rows:
        di = r["di"]
        gd = str(dates[di])[:10]
        mid = str(sids[di])
        side = int(sides[di])
        team_pair = mt.get(mid)
        if team_pair is None:
            own = opp = None
        else:
            team1, team2 = team_pair
            # side0=camp1(blue)=team1, side1=camp2(red)=team2 (verified)
            own_team, opp_team = (team1, team2) if side == 0 else (team2, team1)
        extra = np.zeros((len(r["cand"]), 2), dtype=np.float32)
        covered = 0
        for k, c in enumerate(r["cand"]):
            if team_pair is None:
                continue
            o = pool_strength(idx, own_team, gd, int(c))
            p = pool_strength(idx, opp_team, gd, int(c))
            extra[k] = [o, p]
            covered += 1
        out.append({**r, "x": torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1),
                    "_covered": 1 if team_pair is not None else 0})
    return out


def fit(model, tr, va, args):
    return v27.fit_torch(model, tr, va, args, batch_size=64)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--epochs", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--phase", choices=["ban", "pick", "both"], default="both")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--out", type=Path, default=Path("reports/player_pool_a1.json"))
    args = ap.parse_args()
    torch.set_num_threads(1)

    class A: pass
    a = A(); a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    ext = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.raw_games = ext if ext.exists() else Path("data/processed/_empty_prematch.jsonl")
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    a.label_smooth = 0.0

    data, table = v27.load_splits(a)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]["wide"]
    caps, _ = v31.load_caps(args.caps)
    mt = build_match_team_map()
    idx = build_player_appearance_index()
    print(f"[pp] match-team map {len(mt)} matches; player index {len(idx)} teams", flush=True)

    report = {"seeds": args.seeds, "split": {"test": "2026-10-01~2026-11-01"}, "phases": {}}
    run_phases = PHASES if args.phase == "both" else {args.phase: PHASES[args.phase]}
    for phase, ps in run_phases.items():
        base = {k: v32.build_rows(rows_all[k], data[k], table, ps, phase,
                                  use_caps=(phase == "ban"), caps=caps if phase == "ban" else None,
                                  use_phase=False, prior=None, phase_mode="")
                for k in ("train", "val", "test")}
        plus = {k: add_player_pool(base[k], data[k], mt, idx) for k in ("train", "val", "test")}
        coverage = float(np.mean([r["_covered"] for r in plus["test"]]))
        arch = "attn" if phase == "ban" else "mlp"
        ser_test = [str(data["test"]["series_ids"][r["di"]]) for r in base["test"]]
        arms = {}
        for arm, rows in (("control", base), ("plus_player_pool", plus)):
            allsc = []; perseed = []
            for sd in args.seeds:
                torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase]); np.random.seed(sd)
                m = v27.SetAttentionRanker(rows["train"][0]["x"].shape[1]) if arch == "attn" \
                    else v27.MaskedMLP(rows["train"][0]["x"].shape[1])
                m = fit(m, rows["train"], rows["val"], args)
                sc = v27.score_rows("torch", m, rows["test"]); allsc.append(sc)
                h1, h3 = v27.rank_metrics(rows["test"], sc)
                perseed.append({"seed": sd, "top1": float(h1.mean()), "top3": float(h3.mean())})
                print(f"  [{phase}/{arm}] seed {sd}: t1 {h1.mean():.4f} t3 {h3.mean():.4f}", flush=True)
            ens = [np.mean([s[i] for s in allsc], axis=0) for i in range(len(rows["test"]))]
            e1, e3 = v27.rank_metrics(rows["test"], ens)
            arms[arm] = {"per_seed": perseed, "ens_top1": float(e1.mean()), "ens_top3": float(e3.mean()), "h3": e3}
        byser_c = defaultdict(list); byser_a = defaultdict(list)
        for s, h in zip(ser_test, arms["control"]["h3"]): byser_c[s].append(h)
        for s, h in zip(ser_test, arms["plus_player_pool"]["h3"]): byser_a[s].append(h)
        common = sorted(set(byser_c) & set(byser_a))
        delta = paired_cluster_delta([np.array(byser_c[s]) for s in common],
                                     [np.array(byser_a[s]) for s in common], seed=20261123)
        signs = [round(p["top3"] - c["top3"], 6)
                 for c, p in zip(arms["control"]["per_seed"], arms["plus_player_pool"]["per_seed"])]
        report["phases"][phase] = {
            "coverage": coverage,
            "arms": {k: {kk: vv for kk, vv in v.items() if kk != "h3"} for k, v in arms.items()},
            "paired_series_delta": delta, "per_seed_signs": signs,
            "sign_positive": sum(1 for x in signs if x > 0),
        }
        print(f"  [{phase}] control t3 {arms['control']['ens_top3']:.4f} | +playerpool t3 "
              f"{arms['plus_player_pool']['ens_top3']:.4f} | series d {delta['delta']*100:+.2f}pp "
              f"CI [{delta['ci95'][0]*100:+.2f},{delta['ci95'][1]*100:+.2f}] signs {sum(1 for x in signs if x>0)}/{len(signs)} "
              f"coverage {coverage:.3f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
