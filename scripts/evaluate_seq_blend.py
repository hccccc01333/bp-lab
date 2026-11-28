"""Evaluate a PPO + sequence-BC phase blend on 2026 H1/H2.

H1 is used to tune the per-phase sequence weight; H2 is held out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from kplbp.env.draft import HeroTable  # noqa: E402
from kplbp.paths import GAMES_PARQUET, HEROES_PARQUET, LEAGUES_PARQUET  # noqa: E402
from kplbp.rl.policy import DraftPolicy  # noqa: E402
from kplbp.rl.seq_policy import SeqDraftPolicy  # noqa: E402
import train_bc_kpl as bc  # noqa: E402
import train_bc_seq as seq  # noqa: E402
from tune_blend import logits_for as ppo_logits_for  # noqa: E402

PHASES = {0: "ban1", 1: "pick1", 2: "ban2", 3: "pick2"}


def seq_logits(model: SeqDraftPolicy, data: dict) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for start in range(0, len(data["actions"]), 128):
            idx = torch.arange(start, min(start + 128, len(data["actions"])))
            logits, _ = model(*seq.batch(data, idx))
            out.append(logits)
    return torch.cat(out, 0)


def score(logits: torch.Tensor, data: dict, mask: torch.Tensor) -> dict:
    logp = F.log_softmax(logits[mask], dim=-1)
    return bc.rank_metrics(logp, data["actions"][mask])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppo", type=Path, default=Path("runs/ppo/v3_phase_ft2/policy_final.pt"))
    parser.add_argument("--bc", type=Path, default=Path("runs/bc_kpl_v3/policy_bc.pt"))
    parser.add_argument("--seq", type=Path, default=Path("runs/bc_seq/policy_seq.pt"))
    parser.add_argument("--seq2", type=Path, default=None, help="optional second sequence model for logit averaging")
    parser.add_argument("--seq3", type=Path, default=None, help="optional third sequence model for logit averaging")
    parser.add_argument("--tune-end", default="2026-07-01")
    parser.add_argument("--table-cutoff", default="2026-01-01", help="build hero meta from games before this date")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--series-context", action="store_true")
    parser.add_argument("--dapan", type=Path, default=None)
    parser.add_argument("--dapan-segment", choices=["all", "peak", "top", "match"], default="match")
    parser.add_argument("--dapan-weight", type=float, default=0.4)
    parser.add_argument("--out", type=Path, default=Path("reports/seq_blend_tuning.json"))
    args = parser.parse_args()

    torch.set_num_threads(1)
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[(games["ban_count"] == 5) & (games["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(LEAGUES_PARQUET)
    if "league_name" in leagues.columns:
        games = games.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    games = games.sort_values(["match_id", "game_no"])
    table_cutoff = pd.Timestamp(args.table_cutoff)
    train_all = games[games["date"] < table_cutoff].copy()
    test = games[games["date"] >= "2026-01-01"].copy()
    tune = test[test["date"] < args.tune_end].copy()
    hold = test[test["date"] >= args.tune_end].copy()

    # Same pre-2026 train split as the sequence BC (seed 42, 10% val).
    series_ids = np.array(sorted(train_all["match_id"].astype(str).unique()))
    rng = np.random.default_rng(42)
    rng.shuffle(series_ids)
    val_ids = set(series_ids[: max(1, int(round(len(series_ids) * 0.1)))].tolist())
    train_split = train_all[~train_all["match_id"].astype(str).isin(val_ids)].copy()
    heroes = pd.read_parquet(HEROES_PARQUET)
    hero_ids = sorted(
        int(h) for h in json.loads(Path("data/models/feature_spec_full.json").read_text(encoding="utf-8"))["hero_ids"]
    )
    dapan = None
    if args.dapan is not None:
        from kplbp.data.dapan import load_dapan_prior

        dapan = load_dapan_prior(args.dapan)
    table = bc.build_hero_table(
        hero_ids, train_split, heroes,
        dapan=dapan, dapan_segment=args.dapan_segment, dapan_weight=args.dapan_weight,
    )

    team_vocab_path = Path(args.seq).parent / "team_vocab.json"
    team_vocab = json.loads(team_vocab_path.read_text(encoding="utf-8")) if team_vocab_path.exists() else {}

    def build(df):
        samples, issues = seq.extract(df, table, args.max_steps, args.series_context)
        return seq.to_data(samples, table, team_vocab), issues

    tune_data, tune_issues = build(tune)
    hold_data, hold_issues = build(hold)

    ppo = DraftPolicy.load(args.ppo)
    bcp = DraftPolicy.load(args.bc)
    smod = SeqDraftPolicy.load(args.seq)
    smod2 = SeqDraftPolicy.load(args.seq2) if args.seq2 is not None else None
    smod3 = SeqDraftPolicy.load(args.seq3) if args.seq3 is not None else None
    if smod.config.n_heroes != table.n_heroes:
        raise SystemExit("seq hero-space mismatch")
    if smod2 is not None and smod2.config.n_heroes != table.n_heroes:
        raise SystemExit("seq2 hero-space mismatch")
    if smod3 is not None and smod3.config.n_heroes != table.n_heroes:
        raise SystemExit("seq3 hero-space mismatch")

    la_t = ppo_logits_for(ppo, tune_data)
    lb_t = ppo_logits_for(bcp, tune_data)
    ls_t = seq_logits(smod, tune_data)
    la_h = ppo_logits_for(ppo, hold_data)
    lb_h = ppo_logits_for(bcp, hold_data)
    ls_h = seq_logits(smod, hold_data)
    if smod2 is not None:
        ls_h = 0.5 * (ls_h + seq_logits(smod2, hold_data))
    if smod3 is not None:
        ls_h = (2.0 * ls_h + seq_logits(smod3, hold_data)) / 3.0

    # Reference: PPO + BC phase blend.
    ref_w = [1.0, 0.7, 1.0, 0.5]

    def blend_with_phase(la, lb, ls, w_bc, w_seq, phases_t):
        # w_bc / w_seq are per-phase lists; PPO takes the remainder.
        wb = torch.tensor(w_bc, dtype=torch.float32)[phases_t].unsqueeze(1)
        ws = torch.tensor(w_seq, dtype=torch.float32)[phases_t].unsqueeze(1)
        return (1.0 - wb - ws) * la + wb * lb + ws * ls

    tune_mask = torch.ones(len(tune_data["actions"]), dtype=torch.bool)
    hold_mask = torch.ones(len(hold_data["actions"]), dtype=torch.bool)

    ph_t = torch.as_tensor(tune_data["phases"], dtype=torch.long)
    ph_h = torch.as_tensor(hold_data["phases"], dtype=torch.long)
    ref_tune = score(blend_with_phase(la_t, lb_t, ls_t, ref_w, [0.0] * 4, ph_t), tune_data, tune_mask)
    ref_hold = score(blend_with_phase(la_h, lb_h, ls_h, ref_w, [0.0] * 4, ph_h), hold_data, hold_mask)

    # Tune one sequence weight per phase, keeping the reference BC weights.
    phase_w = []
    grid = {}
    for p, name in PHASES.items():
        mask = torch.as_tensor([ph == p for ph in tune_data["phases"]])
        rows = []
        for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
            wb = list(ref_w)
            ws = [0.0, 0.0, 0.0, 0.0]
            ws[p] = float(w)
            # Keep remaining PPO weight non-negative.
            if wb[p] + ws[p] > 1.0:
                continue
            m = score(blend_with_phase(la_t, lb_t, ls_t, wb, ws, ph_t), tune_data, mask)
            rows.append({"w_seq": float(w), **m})
        best = max(rows, key=lambda x: (x["top3"], -x["log_loss"]))
        phase_w.append(best["w_seq"])
        grid[name] = rows

    seq_hold = score(blend_with_phase(la_h, lb_h, ls_h, ref_w, phase_w, ph_h), hold_data, hold_mask)
    seq_tune = score(blend_with_phase(la_t, lb_t, ls_t, ref_w, phase_w, ph_t), tune_data, tune_mask)
    pure_seq_hold = score(ls_h, hold_data, hold_mask)
    ppo_seq_w = []
    # Also try PPO + seq only (no BC), per phase.
    for p in range(4):
        mask = torch.as_tensor([ph == p for ph in tune_data["phases"]])
        rows = []
        for w in np.round(np.arange(0.0, 1.01, 0.1), 2):
            ws = [0.0, 0.0, 0.0, 0.0]
            ws[p] = float(w)
            m = score(blend_with_phase(la_t, lb_t, ls_t, [0.0] * 4, ws, ph_t), tune_data, mask)
            rows.append({"w_seq": float(w), **m})
        best = max(rows, key=lambda x: (x["top3"], -x["log_loss"]))
        ppo_seq_w.append(best["w_seq"])
    ppo_seq_hold = score(blend_with_phase(la_h, lb_h, ls_h, [0.0] * 4, ppo_seq_w, ph_h), hold_data, hold_mask)
    ppo_seq_tune = score(blend_with_phase(la_t, lb_t, ls_t, [0.0] * 4, ppo_seq_w, ph_t), tune_data, tune_mask)

    # Temperature calibration on H1 (ranking unchanged).
    tune_logits = blend_with_phase(la_t, lb_t, ls_t, [0.0] * 4, ppo_seq_w, ph_t)
    temps = []
    for t in np.round(np.arange(0.5, 3.01, 0.05), 2):
        m = score(tune_logits / float(t), tune_data, tune_mask)
        temps.append({"T": float(t), **m})
    best_t = min(temps, key=lambda x: x["log_loss"])

    full_data, full_issues = build(test)
    la_f = ppo_logits_for(ppo, full_data)
    lb_f = ppo_logits_for(bcp, full_data)
    ls_f = seq_logits(smod, full_data)
    if smod2 is not None:
        ls_f = 0.5 * (ls_f + seq_logits(smod2, full_data))
    if smod3 is not None:
        ls_f = (2.0 * ls_f + seq_logits(smod3, full_data)) / 3.0
    ph_f = torch.as_tensor(full_data["phases"], dtype=torch.long)
    full_mask = torch.ones(len(full_data["actions"]), dtype=torch.bool)
    ref_full = score(blend_with_phase(la_f, lb_f, ls_f, ref_w, [0.0] * 4, ph_f), full_data, full_mask)
    seq_full = score(blend_with_phase(la_f, lb_f, ls_f, ref_w, phase_w, ph_f), full_data, full_mask)
    ppo_seq_full = score(blend_with_phase(la_f, lb_f, ls_f, [0.0] * 4, ppo_seq_w, ph_f), full_data, full_mask)
    ppo_seq_hold_cal = score(
        blend_with_phase(la_h, lb_h, ls_h, [0.0] * 4, ppo_seq_w, ph_h) / best_t["T"],
        hold_data, hold_mask,
    )
    ppo_seq_full_cal = score(
        blend_with_phase(la_f, lb_f, ls_f, [0.0] * 4, ppo_seq_w, ph_f) / best_t["T"],
        full_data, full_mask,
    )
    pure_seq_full = score(ls_f, full_data, full_mask)

    result = {
        "full": {"n": len(full_data["actions"]), "issues": full_issues},
        "tune": {"n": len(tune_data["actions"]), "issues": tune_issues},
        "hold": {"n": len(hold_data["actions"]), "issues": hold_issues},
        "reference_tune": ref_tune,
        "reference_hold": ref_hold,
        "reference_full": ref_full,
        "seq_phase_weights": phase_w,
        "seq_tune": seq_tune,
        "seq_hold": seq_hold,
        "seq_full": seq_full,
        "ppo_seq_phase_weights": ppo_seq_w,
        "ppo_seq_tune": ppo_seq_tune,
        "ppo_seq_hold": ppo_seq_hold,
        "ppo_seq_full": ppo_seq_full,
        "temperature": best_t["T"],
        "ppo_seq_hold_cal": ppo_seq_hold_cal,
        "ppo_seq_full_cal": ppo_seq_full_cal,
        "pure_seq_hold": pure_seq_hold,
        "pure_seq_full": pure_seq_full,
        "grid_tune": grid,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "reference_tune": ref_tune,
        "reference_hold": ref_hold,
        "seq_phase_weights": phase_w,
        "seq_hold": seq_hold,
        "pure_seq_hold": pure_seq_hold,
        "ppo_seq_phase_weights": ppo_seq_w,
        "ppo_seq_hold": ppo_seq_hold,
        "ppo_seq_full": ppo_seq_full,
        "temperature": best_t["T"],
        "ppo_seq_hold_cal": ppo_seq_hold_cal,
        "ppo_seq_full_cal": ppo_seq_full_cal,
    }, ensure_ascii=False, indent=2))
    print(f"[seq-blend] wrote {args.out}")


if __name__ == "__main__":
    main()
