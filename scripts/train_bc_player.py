"""P0: behavior-cloning baseline on 2000-2500 player BP data.

Evaluates whether 102 complete games are enough for a usable ranked-draft
prior.  Split is by player (no player appears in both train and validation).

Usage:
    python scripts/train_bc_player.py
    python scripts/train_bc_player.py --epochs 300 --val-frac 0.2
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import (  # noqa: E402
    DraftState,
    HeroTable,
    N_ROLES,
    ROLE_INDEX,
)
from kplbp.paths import HEROES_PARQUET, REPORTS_DIR, RUNS_DIR  # noqa: E402
from kplbp.rl.policy import DraftPolicy, PolicyConfig  # noqa: E402

GAME_KEYS = ["source_user_id", "gameSeq", "gameSvr", "relaySvr"]


@dataclass
class Sequence:
    player: str
    obs: list
    actions: list
    phases: list
    kinds: list


def build_hero_table(train: pd.DataFrame, hero_ids: list[int], heroes_frame: pd.DataFrame) -> HeroTable:
    by_id = {int(r.hero_id): r for r in heroes_frame.itertuples(index=False)}
    names = []
    roles = np.zeros((len(hero_ids), N_ROLES), dtype=np.float32)
    for i, hid in enumerate(hero_ids):
        row = by_id.get(hid)
        names.append(str(row.hero_name) if row is not None else str(hid))
        role = str(getattr(row, "role", "unknown")) if row is not None else "unknown"
        roles[i, ROLE_INDEX.get(role, ROLE_INDEX["unknown"])] = 1.0

    n_games = train.groupby(GAME_KEYS).ngroups
    pick_counts = train[train["kind"] == "pick"].groupby("hero_id").size()
    ban_counts = train[train["kind"] == "ban"].groupby("hero_id").size()
    pick = np.array([pick_counts.get(h, 0) / max(1, n_games) for h in hero_ids], dtype=np.float32)
    ban = np.array([ban_counts.get(h, 0) / max(1, n_games) for h in hero_ids], dtype=np.float32)
    if pick.max() > 0:
        pick /= pick.max()
    if ban.max() > 0:
        ban /= ban.max()
    return HeroTable(
        hero_ids=tuple(hero_ids),
        names=tuple(names),
        meta_pick_rate=pick,
        meta_ban_rate=ban,
        role_onehot=roles,
    )


def extract_sequences(df: pd.DataFrame, table: HeroTable, expected_actions: int = 20) -> tuple[list[Sequence], dict]:
    hero_index = {h: i for i, h in enumerate(table.hero_ids)}
    valid: list[Sequence] = []
    issues = {"games": 0, "rows": 0, "invalid": 0, "mismatch": 0, "illegal": 0}
    for key, g in df.groupby(GAME_KEYS, dropna=False):
        issues["games"] += 1
        g = g.sort_values("global_order")
        if len(g) != expected_actions:
            issues["invalid"] += 1
            continue
        state = DraftState(
            hero_table=table,
            rules_ban_count=5,
            fearless=False,
            sequence_template="ranked_5",
            bo=1,
        )
        obs, actions, phases, kinds = [], [], [], []
        ok = True
        for row in g.itertuples(index=False):
            if state.done:
                ok = False
                break
            if state.current_side != str(row.team) or state.current_action != str(row.kind):
                issues["mismatch"] += 1
                ok = False
                break
            hid = int(row.hero_id)
            pos = hero_index.get(hid)
            if pos is None or not state.is_legal(pos):
                issues["illegal"] += 1
                ok = False
                break
            obs.append(state.observe())
            actions.append(pos)
            phases.append(str(row.phase))
            kinds.append(str(row.kind))
            state.apply(pos)
        if ok and state.done:
            valid.append(
                Sequence(
                    player=str(g["source_user_id"].iloc[0]),
                    obs=obs,
                    actions=actions,
                    phases=phases,
                    kinds=kinds,
                )
            )
            issues["rows"] += len(actions)
        else:
            issues["invalid"] += 1
    return valid, issues


def to_tensors(seqs: list[Sequence]):
    hf, gf, mask, actions, phases, kinds = [], [], [], [], [], []
    for s in seqs:
        for o, a, p, k in zip(s.obs, s.actions, s.phases, s.kinds):
            hf.append(o.hero_features)
            gf.append(o.global_features)
            mask.append(o.mask)
            actions.append(a)
            phases.append(p)
            kinds.append(k)
    if not actions:
        raise SystemExit("no valid sequences")
    return {
        "hf": torch.as_tensor(np.stack(hf), dtype=torch.float32),
        "gf": torch.as_tensor(np.stack(gf), dtype=torch.float32),
        "mask": torch.as_tensor(np.stack(mask), dtype=torch.bool),
        "actions": torch.as_tensor(np.asarray(actions), dtype=torch.long),
        "phases": phases,
        "kinds": kinds,
    }


def masked_log_softmax_scores(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    scores = scores.masked_fill(~mask, -1e9)
    return F.log_softmax(scores, dim=-1)


def rank_metrics(log_probs: torch.Tensor, actions: torch.Tensor) -> dict:
    logp = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
    order = log_probs.argsort(dim=-1, descending=True)
    rank = (order == actions.unsqueeze(1)).float().argmax(dim=1) + 1
    return {
        "n": int(len(actions)),
        "top1": float((rank <= 1).float().mean()),
        "top3": float((rank <= 3).float().mean()),
        "log_loss": float(-logp.mean()),
        "mrr": float((1.0 / rank.float()).mean()),
    }


def random_metrics(mask: torch.Tensor) -> dict:
    n = mask.sum(dim=1).float()
    return {
        "n": int(mask.shape[0]),
        "top1": float((1.0 / n).mean()),
        "top3": float((torch.clamp(n, max=3) / n).mean()),
        "log_loss": float(torch.log(n).mean()),
        "mrr": float((1.0 / n).mean()),
    }


def frequency_metrics(train: pd.DataFrame, hero_ids: list[int], data: dict) -> dict:
    counts = {}
    for kind in ("pick", "ban"):
        sub = train[train["kind"] == kind].groupby("hero_id").size()
        counts[kind] = np.log1p(np.array([sub.get(h, 0) for h in hero_ids], dtype=np.float32))
    scores = []
    for kind in data["kinds"]:
        scores.append(counts[kind])
    score_t = torch.as_tensor(np.stack(scores), dtype=torch.float32)
    logp = masked_log_softmax_scores(score_t, data["mask"])
    return rank_metrics(logp, data["actions"])


def meta_metrics(data: dict) -> dict:
    hf = data["hf"]
    gf = data["gf"]
    meta_pick = hf[:, :, 7]
    meta_ban = hf[:, :, 8]
    roles = hf[:, :, 9:15]
    own_pick = hf[:, :, 1]
    role_counts = torch.einsum("nh,nhr->nr", own_pick, roles)
    need = torch.clamp(1.0 - role_counts, 0.0, 1.0)
    hero_need = torch.einsum("nhr,nr->nh", roles, need)
    action_pick = gf[:, 1].unsqueeze(1)
    scores = torch.where(
        action_pick > 0.5,
        meta_pick + 0.6 * hero_need,
        meta_ban + 0.35 * meta_pick,
    )
    logp = masked_log_softmax_scores(scores, data["mask"])
    return rank_metrics(logp, data["actions"])


def train_bc(
    train_data: dict,
    val_data: dict,
    n_heroes: int,
    epochs: int,
    lr: float,
    seed: int,
) -> tuple[DraftPolicy, dict]:
    torch.manual_seed(seed)
    policy = DraftPolicy(
        PolicyConfig(
            n_heroes=n_heroes,
            use_prior=False,
            d_hero=16,
            d_hidden=64,
            n_layers=2,
            dropout=0.0,
        )
    )
    # The PPO policy starts near-uniform; for BC a normal head init learns faster.
    torch.nn.init.orthogonal_(policy.logit_head.weight, gain=1.0)
    torch.nn.init.zeros_(policy.logit_head.bias)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_data["actions"])
    best = {"val_log_loss": float("inf"), "epoch": 0, "state": None}
    history = []
    patience = 40
    bad = 0
    for epoch in range(1, epochs + 1):
        policy.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, 64):
            idx = perm[start : start + 64]
            logits, _ = policy(train_data["hf"][idx], train_data["gf"][idx], train_data["mask"][idx])
            loss = F.cross_entropy(logits, train_data["actions"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            opt.step()
            total += float(loss) * len(idx)
        policy.eval()
        with torch.no_grad():
            logits, _ = policy(val_data["hf"], val_data["gf"], val_data["mask"])
            val_loss = float(F.cross_entropy(logits, val_data["actions"]))
            val_top1 = float((logits.argmax(dim=-1) == val_data["actions"]).float().mean())
        if epoch % 20 == 0 or epoch == 1:
            print(f"[bc] epoch {epoch:4d} train_loss={total / n:.4f} val_loss={val_loss:.4f} val_top1={val_top1:.3f}")
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_top1": val_top1})
        if val_loss < best["val_log_loss"] - 1e-5:
            best = {
                "val_log_loss": val_loss,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in policy.state_dict().items()},
            }
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"[bc] early stop at epoch {epoch}")
                break
    if best["state"] is not None:
        policy.load_state_dict(best["state"])
    policy.eval()
    return policy, {"best_epoch": best["epoch"], "best_val_loss": best["val_log_loss"], "history": history}


def split_half_correlation(df: pd.DataFrame, seed: int = 42) -> dict:
    players = sorted(df["source_user_id"].astype(str).unique())
    rng = np.random.default_rng(seed)
    rng.shuffle(players)
    half = set(players[: len(players) // 2])
    df = df.copy()
    df["half"] = df["source_user_id"].astype(str).isin(half)
    stats = {}
    for half_name, sub in (("a", df[df["half"]]), ("b", df[~df["half"]])):
        n_games = sub.groupby(GAME_KEYS).ngroups
        picks = sub[sub["kind"] == "pick"].groupby("hero_id").size()
        bans = sub[sub["kind"] == "ban"].groupby("hero_id").size()
        stats[half_name] = {
            "games": int(n_games),
            "pick": picks,
            "ban": bans,
        }
    heroes = sorted(set(stats["a"]["pick"].index) | set(stats["b"]["pick"].index))
    common = [
        h for h in heroes
        if stats["a"]["pick"].get(h, 0) + stats["a"]["ban"].get(h, 0) >= 5
        and stats["b"]["pick"].get(h, 0) + stats["b"]["ban"].get(h, 0) >= 5
    ]
    if len(common) < 3:
        return {"n": len(common), "pick_spearman": None, "ban_spearman": None}
    a_pick = np.array([stats["a"]["pick"].get(h, 0) / max(1, stats["a"]["games"]) for h in common])
    b_pick = np.array([stats["b"]["pick"].get(h, 0) / max(1, stats["b"]["games"]) for h in common])
    a_ban = np.array([stats["a"]["ban"].get(h, 0) / max(1, stats["a"]["games"]) for h in common])
    b_ban = np.array([stats["b"]["ban"].get(h, 0) / max(1, stats["b"]["games"]) for h in common])
    return {
        "n": len(common),
        "pick_spearman": float(spearmanr(a_pick, b_pick).statistic),
        "ban_spearman": float(spearmanr(a_ban, b_ban).statistic),
        "mean_pick_a": float(a_pick.mean()),
        "mean_pick_b": float(b_pick.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/player_bp_peak.parquet"))
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--val-frac", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "bc_player")
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "bc_player_metrics.json")
    args = parser.parse_args()

    torch.set_num_threads(1)
    df = pd.read_parquet(args.data)
    if "bp_complete" in df.columns:
        df = df[df["bp_complete"].astype(bool)]
    df = df.dropna(subset=GAME_KEYS + ["hero_id", "global_order"])
    n_games = df.groupby(GAME_KEYS).ngroups
    print(f"[bc] games={n_games} rows={len(df)} players={df['source_user_id'].nunique()}")

    players = sorted(df["source_user_id"].astype(str).unique())
    rng = np.random.default_rng(args.seed)
    rng.shuffle(players)
    n_val = max(1, int(round(len(players) * args.val_frac)))
    val_players = set(players[:n_val])
    train_players = set(players[n_val:])
    train = df[df["source_user_id"].astype(str).isin(train_players)].copy()
    val = df[df["source_user_id"].astype(str).isin(val_players)].copy()
    print(
        f"[bc] train players={len(train_players)} games={train.groupby(GAME_KEYS).ngroups} | "
        f"val players={len(val_players)} games={val.groupby(GAME_KEYS).ngroups}"
    )

    hero_ids = sorted(int(h) for h in df["hero_id"].dropna().unique())
    heroes_frame = pd.read_parquet(args.heroes)
    table = build_hero_table(train, hero_ids, heroes_frame)
    train_seqs, train_issues = extract_sequences(train, table)
    val_seqs, val_issues = extract_sequences(val, table)
    print(f"[bc] sequences train={len(train_seqs)} val={len(val_seqs)}")
    if not train_seqs or not val_seqs:
        raise SystemExit(f"no sequences: train={train_issues} val={val_issues}")

    train_data = to_tensors(train_seqs)
    val_data = to_tensors(val_seqs)
    policy, info = train_bc(train_data, val_data, len(hero_ids), args.epochs, args.lr, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    policy.save(args.out / "policy_bc.pt")

    with torch.no_grad():
        logits, _ = policy(val_data["hf"], val_data["gf"], val_data["mask"])
        logp = F.log_softmax(logits, dim=-1)
        bc = rank_metrics(logp, val_data["actions"])
        bc.update({"best_epoch": info["best_epoch"], "best_val_loss": info["best_val_loss"]})
    random = random_metrics(val_data["mask"])
    frequency = frequency_metrics(train, hero_ids, val_data)
    meta = meta_metrics(val_data)

    corr = split_half_correlation(df, seed=args.seed)
    verdict = "insufficient"
    if (
        bc["top1"] > max(frequency["top1"], meta["top1"]) + 0.01
        and corr.get("pick_spearman") is not None
        and corr["pick_spearman"] > 0.6
        and corr.get("ban_spearman") is not None
        and corr["ban_spearman"] > 0.6
    ):
        verdict = "usable_prior"
    elif bc["top1"] > random["top1"] + 0.01:
        verdict = "weak_signal_expand_to_300"

    report = {
        "dataset": {"games": int(n_games), "rows": int(len(df)), "players": int(df["source_user_id"].nunique())},
        "split": {
            "train_players": len(train_players),
            "val_players": len(val_players),
            "train_games": int(train.groupby(GAME_KEYS).ngroups),
            "val_games": int(val.groupby(GAME_KEYS).ngroups),
        },
        "template_check": {"train": train_issues, "val": val_issues},
        "bc": bc,
        "random": random,
        "frequency": frequency,
        "meta": meta,
        "split_half": corr,
        "verdict": verdict,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("bc", "random", "frequency", "meta", "split_half", "verdict")}, ensure_ascii=False, indent=2))
    print(f"[bc] wrote {args.out / 'policy_bc.pt'} and {args.report}")


if __name__ == "__main__":
    main()
