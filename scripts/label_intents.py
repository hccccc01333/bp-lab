"""Weak-supervision intent labeler for BP hands (v1 draft).

Assigns one of 5 PICK intents / 5 BAN intents to each coach action using only
information visible *at that hand*, plus a few static/as-of priors.  Intents
are computed as scores over the action hero, then compared against the other
legal candidates via relative ranking (top-20% = fires) to be version-robust.

This is a LABELER, not a predictor: it produces weak labels for training an
intent-conditioned selector.  The labeler itself sees the action (that is how
weak supervision works); the downstream predictor will only see prefix state.

Intent set (P5 dropped: unobservable from a single game; see bp_series_framework §3.1)
    PICK: P1 strength | P2 combo-complete | P3 counter | P4 replacement | P6 role-fill
    BAN:  B1 break-combo | B2 deny-counter | B3 protect-system | B4 value-deny | B5 cross-game-target

Usage
-----
    python -I scripts/label_intents.py
"""

from __future__ import annotations
import os

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mutual_info_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import evaluate_selector_v27 as v27  # noqa: E402
from evaluate_camp_relation_prior import load_relation_matrices  # noqa: E402

PICK_INTENTS = ["P1_strength", "P2_combo", "P3_counter", "P4_replace", "P6_rolefill"]
BAN_INTENTS = ["B1_break_combo", "B2_deny_counter", "B3_protect", "B4_value_deny", "B5_cross_game"]
ALL_INTENTS = PICK_INTENTS + BAN_INTENTS


def pct_rank(x: np.ndarray, v: float) -> float:
    """fraction of x strictly below v (0..1); high = v is large."""
    return float((x < v).mean()) if len(x) else 0.5


def build_series_used(games: pd.DataFrame) -> dict[tuple[str, int], dict[str, set[int]]]:
    """(match_id, game_no) -> {'blue': used_hero_ids, 'red': ...} from earlier games."""
    by_series: dict[str, list] = defaultdict(list)
    for r in games.itertuples(index=False):
        by_series[str(r.match_id)].append(r)
    out = {}
    for mid, rows in by_series.items():
        rows = sorted(rows, key=lambda r: int(r.game_no))
        used = {"blue": set(), "red": set()}
        for r in rows:
            out[(mid, int(r.game_no))] = {"blue": set(used["blue"]), "red": set(used["red"])}
            used["blue"].update(int(h) for h in r.picks_blue)
            used["red"].update(int(h) for h in r.picks_red)
    return out


def label_split(data: dict, table, counter, duo, trio, hero_role, hero_caps,
                series_used, top_frac: float = 0.20):
    """Return per-decision dict with intent scores + single weak label."""
    hero_ids = [int(h) for h in table.hero_ids]           # table idx -> hero id
    pos_of = {h: i for i, h in enumerate(hero_ids)}       # hero id -> table idx
    meta_pick = np.asarray(table.meta_pick_rate, dtype=float)
    meta_ban = np.asarray(table.meta_ban_rate, dtype=float)
    n = len(data["actions"])
    out = []
    last = defaultdict(lambda: {"blue": [], "red": []})    # (mid) rolling bans seen

    for i in range(n):
        kind = data["kinds"][i]
        side = int(data["sides"][i])                       # 0 blue / 1 red
        own = "blue" if side == 0 else "red"
        opp = "red" if side == 0 else "blue"
        action_idx = int(data["actions"][i])
        action_hid = hero_ids[action_idx]
        mid = data["series_ids"][i]
        gno = int(data["game_nos"][i])

        # reconstruct visible prefix (before this hand)
        ph = np.asarray(data["prefix_heroes"][i])
        pk = np.asarray(data["prefix_kind"][i])
        ps = np.asarray(data["prefix_side"][i])
        sl = int(data["seq_len"][i])
        ph, pk, ps = ph[:sl], pk[:sl], ps[:sl]
        own_picks = [int(hero_ids[p]) for p, k, s in zip(ph, pk, ps) if k == 1 and s == side]
        opp_picks = [int(hero_ids[p]) for p, k, s in zip(ph, pk, ps) if k == 1 and s != side]
        own_bans = [int(hero_ids[p]) for p, k, s in zip(ph, pk, ps) if k == 0 and s == side]
        opp_bans = [int(hero_ids[p]) for p, k, s in zip(ph, pk, ps) if k == 0 and s != side]

        cand = np.asarray(data["binary"][i]).shape  # noqa: F841  (binary is present but unused here)
        # use the candidate pool from prefix? no — candidates are all legal heroes;
        # use meta arrays as the ranking universe (stable across hands)
        all_rank = np.arange(len(hero_ids))

        scores = {}
        if kind == "pick":
            own_p = [pos_of[h] for h in own_picks if h in pos_of]
            opp_p = [pos_of[h] for h in opp_picks if h in pos_of]
            ap = action_idx
            # P1 strength: meta pick high, no strong relation to visible picks
            scores["P1_strength"] = pct_rank(meta_pick, meta_pick[ap]) * 1.0
            # P2 combo: strong duo/trio with own picks
            duo_s = float(duo[ap][own_p].max()) if own_p else 0.0
            trio_s = float(trio[ap][own_p].max()) if own_p else 0.0
            combo_ref = np.maximum(duo[:, own_p].max(1), trio[:, own_p].max(1)) if own_p else np.zeros(len(hero_ids))
            scores["P2_combo"] = pct_rank(combo_ref, max(duo_s, trio_s)) * (1.0 if own_p else 0.0)
            # P3 counter: counters opponent visible picks
            if opp_p:
                ctr = float(counter[ap][opp_p].max())
                ref = counter[:, opp_p].max(1)
                scores["P3_counter"] = pct_rank(ref, ctr)
            else:
                scores["P3_counter"] = 0.0
            # P4 replacement: a core we wanted got banned, same role+similar caps
            banned_core = [h for h in opp_bans if h in pos_of]
            if banned_core:
                bpos = [pos_of[h] for h in banned_core]
                strength_b = meta_pick[bpos]
                best = int(np.argmax(strength_b))
                bh = banned_core[best]
                role_match = float(hero_role.get(action_hid, "") == hero_role.get(bh, "") and hero_role.get(action_hid, "") != "")
                ca = np.asarray(hero_caps.get(action_hid, np.zeros(8)), dtype=float)
                cb = np.asarray(hero_caps.get(bh, np.zeros(8)), dtype=float)
                sim = float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb) + 1e-8)) if ca.any() else 0.0
                scores["P4_replace"] = 0.6 * role_match + 0.4 * sim
            else:
                scores["P4_replace"] = 0.0
            # P6 role-fill: fills a missing role in own lineup
            own_roles = [hero_role.get(h, "") for h in own_picks]
            missing = [r for r in set(hero_role.values()) if r and r not in own_roles]
            ar = hero_role.get(action_hid, "")
            scores["P6_rolefill"] = 1.0 if ar in missing else 0.0
        else:
            own_p = [pos_of[h] for h in own_picks if h in pos_of]
            opp_p = [pos_of[h] for h in opp_picks if h in pos_of]
            ap = action_idx
            # B1 break combo: combos with opponent visible picks
            if opp_p:
                d = float(duo[ap][opp_p].max()); t = float(trio[ap][opp_p].max())
                ref = np.maximum(duo[:, opp_p].max(1), trio[:, opp_p].max(1))
                scores["B1_break_combo"] = pct_rank(ref, max(d, t))
            else:
                scores["B1_break_combo"] = 0.0
            # B2 deny counter: the ban hero counters our visible picks
            if own_p:
                c = float(counter[ap][own_p].max())
                ref = counter[:, own_p].max(1)
                scores["B2_deny_counter"] = pct_rank(ref, c)
            else:
                scores["B2_deny_counter"] = 0.0
            # B3 protect system: combos with our own picks (we ban so opp can't take it)
            if own_p:
                d = float(duo[ap][own_p].max()); t = float(trio[ap][own_p].max())
                ref = np.maximum(duo[:, own_p].max(1), trio[:, own_p].max(1))
                scores["B3_protect"] = pct_rank(ref, max(d, t))
            else:
                scores["B3_protect"] = 0.0
            # B4 value deny: high meta ban rate
            scores["B4_value_deny"] = pct_rank(meta_ban, meta_ban[ap])
            # B5 cross-game target: opponent used it earlier in series
            prev = series_used.get((mid, gno), {})
            scores["B5_cross_game"] = 1.0 if action_hid in prev.get(opp, set()) else 0.0

        # single weak label: PRIORITY order (specific intents beat generic ones).
        # Raw-score max is wrong here: binary rolefill (1.0) would beat every
        # percentile score.  Priority encodes "a counter pick is more specific
        # than merely filling a role".
        names = PICK_INTENTS if kind == "pick" else BAN_INTENTS
        priority = (["P4_replace", "P3_counter", "P2_combo", "P1_strength", "P6_rolefill"]
                    if kind == "pick" else
                    ["B1_break_combo", "B2_deny_counter", "B5_cross_game", "B3_protect", "B4_value_deny"])
        label = None
        for k in priority:
            thr = 1.0 if k in ("P6_rolefill", "B5_cross_game") else (1.0 - top_frac)
            if scores[k] >= thr:
                label = k
                break
        out.append({"i": i, "kind": kind, "phase": int(data["phases"][i]),
                    "label": label, "scores": scores, "action_hid": action_hid,
                    "own_picks": own_picks, "opp_picks": opp_picks,
                    "own_bans": own_bans, "opp_bans": opp_bans, "mid": mid, "gno": gno})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--relations", type=Path, default=Path("data/processed/camp_hero_relations_ui.jsonl"))
    ap.add_argument("--caps", type=Path, default=Path("data/kb/hero_capabilities_133.csv"))
    ap.add_argument("--rows-cache", type=Path, default=Path("runs/selector_v27_rows.pt"))
    ap.add_argument("--out", type=Path, default=Path("reports/intent_labels.json"))
    ap.add_argument("--labels-cache", type=Path, default=Path("runs/intent_labels.pt"))
    ap.add_argument("--top-frac", type=float, default=0.20)
    args = ap.parse_args()

    # reuse v27 defaults for load_splits via a tiny stand-in namespace
    class A: pass
    a = A()
    a.meta = Path("runs/agent_kpl_v12_patch/hero_meta.npz")
    a.patch_descriptors = Path("runs/agent_kpl_v12_patch/patch_descriptors.npz")
    a.ranked_meta = Path("data/processed/camp_ranked_meta.npz")
    a.raw_games = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
    a.train_start, a.train_end = "2026-08-01", "2026-09-01"
    a.val_start, a.val_end = "2026-09-01", "2026-10-01"
    a.test_start, a.test_end = "2026-10-01", "2026-11-01"
    data, table = v27.load_splits(a)

    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    hero_ids = [int(h) for h in table.hero_ids]
    name_to_id = dict(zip(heroes["hero_name"].astype(str), heroes["hero_id"].astype(int)))
    counter, duo, trio, rstats = load_relation_matrices(args.relations, hero_ids, name_to_id)
    hero_role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    caps_df = pd.read_csv(args.caps)
    core = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]
    hero_caps = {int(r.hero_id): np.array([float(r[c]) for c in core]) for _, r in caps_df.iterrows()}

    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    series_used = build_series_used(games)

    report = {"relation_stats": rstats, "top_frac": args.top_frac, "splits": {}}
    label_cache = {}
    for split in ("train", "val", "test"):
        labels = label_split(data[split], table, counter, duo, trio, hero_role, hero_caps,
                             series_used, args.top_frac)
        label_cache[split] = labels
        kinds = [x["kind"] for x in labels]
        lab = [x["label"] for x in labels]
        n_lab = sum(l is not None for l in lab)
        counts = {}
        for k in ALL_INTENTS:
            sub = [x for x in labels if x["label"] == k]
            counts[k] = len(sub)
        by_phase = {}
        for ph in range(4):
            sub = [x for x in labels if x["phase"] == ph]
            by_phase[f"phase{ph}"] = {"n": len(sub), "labeled": sum(x["label"] is not None for x in sub)}
        # continuous score diagnostics (how often each intent is "on" at top_frac)
        score_stats = {}
        for k in ALL_INTENTS:
            vals = np.array([x["scores"].get(k, 0.0) for x in labels])
            fired = (vals >= (1.0 if k in ("P6_rolefill", "B5_cross_game") else 1.0 - args.top_frac))
            score_stats[k] = {"mean": float(vals.mean()), "fire_rate": float(fired.mean())}
        r = {"n": len(labels), "labeled": n_lab, "coverage": n_lab / max(len(labels), 1),
             "counts": counts, "by_phase": by_phase, "score_stats": score_stats}
        report["splits"][split] = r
        print(f"[{split}] n={r['n']} coverage={r['coverage']:.3f}", flush=True)
        print("  counts: " + " ".join(f"{k}={v}" for k, v in counts.items()), flush=True)
        print("  fire:   " + " ".join(f"{k[:12]}={score_stats[k]['fire_rate']:.2f}" for k in ALL_INTENTS), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    args.labels_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(label_cache, args.labels_cache)
    print(f"[out] {args.out}")
    print(f"[save] {args.labels_cache}")


if __name__ == "__main__":
    main()
