"""v35: rolling as-of team style (BPCoach F5 + opponent adaptation).

README already records that a *static* team prior was a negative result.  The
difference here is the semantics BPCoach's interviews point at: a coach bans what
the opponent has been *recently* comfortable on, not what the team's identity is.
So every feature is built **as of the match date**, from that team's previous N
games only -- strictly before the current date, never the current series.

Per candidate hero h:

    own_pref[h], opp_pref[h]   smoothed hero pick rate over the team's last N games
    pref_diff                  opp_pref - own_pref
    own_style_cos, opp_style_cos
                               cosine between the team's capability style vector
                               (mean capability bits of its recent picks) and h

Smoothing: (count + alpha * global_rate) / (picks + alpha), so a team with three
games of history does not produce a spiky prior.

Control: the identical rows without these five columns, scored from the frozen
v31raw (ban) / v29np (pick) checkpoints, paired bootstrap.

Usage
-----
    python scripts/evaluate_selector_v35_teamstyle.py --seeds 42 43 44 45
"""

from __future__ import annotations
import os

import argparse
import copy
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_selector_v28 import append_composition  # noqa: E402
from evaluate_selector_v31_capabilities import append_capabilities, load_caps  # noqa: E402
from evaluate_selector_v33_exchange import score_frozen  # noqa: E402

PHASES = {"ban": {0, 2}, "pick": {1, 3}}
WINDOW = 40


def as_list(v):
    return [] if v is None or isinstance(v, float) else [int(x) for x in v]


def build_history(games: pd.DataFrame):
    """team -> chronological [(date, [hero ids])] and global hero rates."""
    hist: dict[int, list[tuple[pd.Timestamp, list[int]]]] = defaultdict(list)
    counts: dict[int, int] = defaultdict(int)
    total = 0
    g = games.sort_values(["date", "game_no"])
    for _, r in g.iterrows():
        date = pd.Timestamp(r["date"])
        for team_col, pick_col in (("blue_team_id", "picks_blue"),
                                   ("red_team_id", "picks_red")):
            picks = as_list(r[pick_col])
            if not picks:
                continue
            hist[int(r[team_col])].append((date, picks))
            for h in picks:
                counts[h] += 1
            total += len(picks)
    global_rate = {h: c / max(total, 1) for h, c in counts.items()}
    return hist, global_rate


def asof_profile(hist, global_rate, caps, hero_id_of, cap_keys, team: int,
                 date: pd.Timestamp, alpha: float = 20.0):
    """Smoothed hero preference + capability style from the team's last N games."""
    games = [(d, p) for d, p in hist.get(team, []) if d < date][-WINDOW:]
    counts: dict[int, int] = defaultdict(int)
    style = np.zeros(len(cap_keys), dtype=float)
    n = 0
    for _, picks in games:
        for h in picks:
            counts[h] += 1
            n += 1
            bits = caps.get(h, {})
            style += np.asarray([bits.get(k, 0.0) for k in cap_keys], dtype=float)
    denom = n + alpha
    pref = {h: (c + alpha * global_rate.get(h, 0.0)) / denom for h, c in counts.items()}
    default = alpha / denom
    if n:
        style /= n
    return pref, default, style


def append_team_style(rows, data, table, caps, hist, global_rate):
    hero_id_of = {i: int(h) for i, h in enumerate(table.hero_ids)}
    games = pd.read_parquet("data/processed/games.parquet")
    side_lookup = {}
    for _, r in games.iterrows():
        side_lookup[(str(r["match_id"]), int(r["game_no"]))] = (
            int(r["blue_team_id"]), int(r["red_team_id"]))
    cap_keys = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]

    def cap_vec(hid: int) -> np.ndarray:
        bits = caps.get(hid, {})
        v = np.asarray([bits.get(k, 0.0) for k in cap_keys], dtype=float)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm > 0 else v

    out = []
    cache: dict = {}
    for r in rows:
        i = r["di"]
        key = (str(data["series_ids"][i]), int(data["game_nos"][i]))
        teams = side_lookup.get(key)
        if teams is None:
            r = dict(r)
            r["x"] = torch.cat([r["x"], torch.zeros((len(r["cand"]), 5))], dim=1)
            out.append(r)
            continue
        side = int(data["sides"][i])
        own_team, opp_team = teams if side == 0 else (teams[1], teams[0])
        date = pd.Timestamp(data["dates"][i])
        ckey = (own_team, opp_team, str(date))
        if ckey not in cache:
            own = asof_profile(hist, global_rate, caps, hero_id_of, cap_keys, own_team, date)
            opp = asof_profile(hist, global_rate, caps, hero_id_of, cap_keys, opp_team, date)
            cache[ckey] = (own, opp)
        (own_pref, own_def, own_style), (opp_pref, opp_def, opp_style) = cache[ckey]

        extra = []
        for c in r["cand"]:
            hid = hero_id_of[int(c)]
            vec = cap_vec(hid)
            extra.append([
                float(own_pref.get(hid, own_def)),
                float(opp_pref.get(hid, opp_def)),
                float(opp_pref.get(hid, opp_def) - own_pref.get(hid, own_def)),
                float(np.dot(vec, own_style)),
                float(np.dot(vec, opp_style)),
            ])
        r = dict(r)
        r["x"] = torch.cat([r["x"], torch.tensor(extra, dtype=torch.float32)], dim=1)
        out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45])
    ap.add_argument("--pool", default="wide", choices=["base", "wide", "full"])
    ap.add_argument("--epochs", type=int, default=260)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--label-smooth", type=float, default=0.0)
    ap.add_argument("--save-prefix", type=Path, default=None)
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--cache", type=Path, default=Path("runs/selector_v25_cache.pt"))
    ap.add_argument("--ref-ban", type=Path, default=Path("runs/selector_v31raw_ens_ban.pt"))
    ap.add_argument("--ref-pick", type=Path, default=Path("runs/selector_v29np_ens_pick.pt"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--out", type=Path, default=Path("reports/selector_v35_teamstyle.json"))
    ap.add_argument("--meta", type=Path, default=Path("runs/agent_kpl_v12_patch/hero_meta.npz"))
    ap.add_argument("--patch-descriptors", type=Path,
                    default=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"))
    ap.add_argument("--ranked-meta", type=Path, default=Path("data/processed/camp_ranked_meta.npz"))
    ap.add_argument("--raw-games", type=Path,
                    default=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl")
    ap.add_argument("--train-start", default="2026-08-01")
    ap.add_argument("--train-end", default="2026-09-01")
    ap.add_argument("--val-start", default="2026-09-01")
    ap.add_argument("--val-end", default="2026-10-01")
    ap.add_argument("--test-start", default="2026-10-01")
    ap.add_argument("--test-end", default="2026-11-01")
    args = ap.parse_args()

    torch.set_num_threads(4)
    data, table = v27.load_splits(args)
    rows_all = torch.load(args.rows_cache, map_location="cpu", weights_only=False)["rows"]
    caps, _ = load_caps(args.caps)
    games = pd.read_parquet("data/processed/games.parquet")
    hist, global_rate = build_history(games)
    print(f"[style] teams={len(hist)} heroes={len(global_rate)}", flush=True)

    report = {"pool": args.pool, "seeds": args.seeds, "window": WINDOW, "phases": {}}
    for phase, ps in PHASES.items():
        rows = {k: [r for r in rows_all[args.pool][k] if r["ph"] in ps]
                for k in ("train", "val", "test")}
        rows = {k: append_composition(v, data[k], table) for k, v in rows.items()}
        if phase == "ban":
            rows = {k: append_capabilities(v, data[k], table, caps, "raw")
                    for k, v in rows.items()}
        else:
            rows = {k: v27.drop_player(v, 6) for k, v in rows.items()}
        ref_sc = score_frozen(args.ref_ban if phase == "ban" else args.ref_pick, rows["test"])
        r1, r3 = v27.rank_metrics(rows["test"], ref_sc)
        rows = {k: append_team_style(v, data[k], table, caps, hist, global_rate)
                for k, v in rows.items()}
        tr, va, te = rows["train"], rows["val"], rows["test"]

        arch = "attn" if phase == "ban" else "mlp"
        d_in = tr[0]["x"].shape[1]
        state_dicts, per_seed, all_scores = [], [], []
        for sd in args.seeds:
            torch.manual_seed(sd * 100 + v27.PHASE_SEED_OFFSET[phase])
            np.random.seed(sd)
            model = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
            model = v27.fit_torch(model, tr, va, args)
            _, v3 = v27.rank_metrics(va, v27.score_rows("torch", model, va))
            h1, h3 = v27.rank_metrics(te, v27.score_rows("torch", model, te))
            state_dicts.append(copy.deepcopy(model.state_dict()))
            per_seed.append({"seed": sd, "val_top3": float(v3.mean()),
                             "test_top1": float(h1.mean()), "test_top3": float(h3.mean())})
            print(f"  [{phase}] seed {sd}: val {v3.mean():.4f} test3 {h3.mean():.4f}", flush=True)

        x, _y, pad = v27.pack(te)
        with torch.no_grad():
            for sd_dict in state_dicts:
                m = v27.SetAttentionRanker(d_in) if arch == "attn" else v27.MaskedMLP(d_in)
                m.load_state_dict(sd_dict)
                m.eval()
                all_scores.append(v27.split_packed(m(x, pad).numpy(), te))
        ens = [np.mean([s[i] for s in all_scores], axis=0) for i in range(len(te))]
        e1, e3 = v27.rank_metrics(te, ens)
        entry = {
            "arch": arch, "input_dim": d_in,
            "ref_top3": float(r3.mean()), "ens_top1": float(e1.mean()),
            "ens_top3": float(e3.mean()),
            "paired_vs_ref": v27.paired_delta(r3, e3), "per_seed": per_seed,
        }
        report["phases"][phase] = entry
        print(f"  [{phase}] ENS {e3.mean():.4f} | ref {r3.mean():.4f} "
              f"({entry['paired_vs_ref']['delta']*100:+.2f}pp "
              f"CI[{entry['paired_vs_ref']['ci95'][0]*100:+.2f},"
              f"{entry['paired_vs_ref']['ci95'][1]*100:+.2f}])", flush=True)
        if args.save_prefix is not None:
            out = Path(f"{args.save_prefix}_{phase}.pt")
            torch.save({
                "state_dicts": state_dicts, "input_dim": d_in, "arch": arch,
                "pool": args.pool, "pool_topk": v27.POOL_K[args.pool],
                "composition": True, "capabilities": "raw" if phase == "ban" else None,
                "team_style": True, "use_player": phase == "ban", "use_freq": False,
                "phase": phase, "seeds": per_seed,
                "ensemble_top1": float(e1.mean()), "ensemble_top3": float(e3.mean()),
            }, out)
            print(f"  [save] {out}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[out] {args.out}")


if __name__ == "__main__":
    main()
