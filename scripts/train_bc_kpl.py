"""Behavior cloning on KPL 5-ban drafts (2024-10 onwards).

Replays every series with the real KPL sequence and global-BP used pools,
then trains the same hero-token policy used by PPO to imitate the actual
professional action at each decision point.

The 2026 season is a pure temporal hold-out: it is never used for training
or early stopping.  Series that do not replay cleanly (missing bans or a
global-BP violation) are dropped whole.

Usage:
    python scripts/train_bc_kpl.py --epochs 200
    python scripts/train_bc_kpl.py --test-year 2026 --out runs/bc_kpl
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kplbp.env.draft import (  # noqa: E402
    DraftState,
    HeroTable,
    N_ROLES,
    ROLE_INDEX,
)
from kplbp.paths import (  # noqa: E402
    GAMES_PARQUET,
    HEROES_PARQUET,
    LEAGUES_PARQUET,
    REPORTS_DIR,
    RUNS_DIR,
)
from kplbp.rl.policy import DraftPolicy, PolicyConfig  # noqa: E402

GAME_KEYS = ["match_id", "game_no"]
# Placeholder used by the hero-level rework variant: the action slot is kept
# but contributes no hero identity (and no training sample).
LEGACY_ID = 0


@dataclass
class Sample:
    # Compact per-state storage: 13 binary hero features only.  Meta rates and
    # roles are shared across states and expanded at batch time.
    binary: np.ndarray  # (13, n_heroes) uint8
    gf: np.ndarray  # (16,) float16
    mask: np.ndarray  # (n_heroes,) bool
    action: int
    kind: str
    phase: int
    side: str
    game_no: int
    series_id: str
    own_team_id: str
    opp_team_id: str
    weight: float = 1.0


def build_hero_table(
    hero_ids: list[int],
    train: pd.DataFrame,
    heroes_frame: pd.DataFrame,
    dapan: dict | None = None,
    dapan_segment: str = "match",
    dapan_weight: float = 0.4,
) -> HeroTable:
    by_id = {int(r.hero_id): r for r in heroes_frame.itertuples(index=False)}
    names: list[str] = []
    roles = np.zeros((len(hero_ids), N_ROLES), dtype=np.float32)
    for i, hid in enumerate(hero_ids):
        row = by_id.get(hid)
        names.append(str(row.hero_name) if row is not None else str(hid))
        role = str(getattr(row, "role", "unknown")) if row is not None else "unknown"
        roles[i, ROLE_INDEX.get(role, ROLE_INDEX["unknown"])] = 1.0

    n_games = train.groupby("match_id").ngroups
    # picks/bans are stored for both sides; count each hero once per game-side
    pick_counts = pd.concat(
        [train.explode("picks_blue")["picks_blue"], train.explode("picks_red")["picks_red"]]
    ).value_counts()
    ban_counts = pd.concat(
        [train.explode("bans_blue")["bans_blue"], train.explode("bans_red")["bans_red"]]
    ).value_counts()
    pick = np.array([pick_counts.get(h, 0) / max(1, n_games) for h in hero_ids], dtype=np.float32)
    ban = np.array([ban_counts.get(h, 0) / max(1, n_games) for h in hero_ids], dtype=np.float32)
    if dapan is not None:
        from kplbp.data.dapan import get_metric

        for i, hid in enumerate(hero_ids):
            dp = get_metric(dapan, hid, dapan_segment, "pick_rate")
            db = get_metric(dapan, hid, dapan_segment, "ban_rate")
            if dp is not None:
                pick[i] = (1.0 - dapan_weight) * pick[i] + dapan_weight * float(dp)
            if db is not None:
                ban[i] = (1.0 - dapan_weight) * ban[i] + dapan_weight * float(db)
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


def replay_series(
    series: pd.DataFrame,
    table: HeroTable,
    hero_pos: dict[int, int],
) -> tuple[list[Sample], str | None]:
    """Replay one series in game order.  Returns (samples, error)."""
    used: dict[str, set[int]] = {}
    out: list[Sample] = []
    for row in series.sort_values("game_no").itertuples(index=False):
        blue_bans = [int(x) for x in row.bans_blue]
        red_bans = [int(x) for x in row.bans_red]
        blue_picks = [int(x) for x in row.picks_blue]
        red_picks = [int(x) for x in row.picks_red]
        if len(blue_bans) < 5 or len(red_bans) < 5:
            return [], "short_bans"

        blue_team = str(row.blue_team_id)
        red_team = str(row.red_team_id)
        blue_score = getattr(row, "series_score_blue_before", 0)
        red_score = getattr(row, "series_score_red_before", 0)
        blue_score = 0 if pd.isna(blue_score) else int(blue_score)
        red_score = 0 if pd.isna(red_score) else int(red_score)
        state = DraftState(
            hero_table=table,
            rules_ban_count=5,
            fearless=True,
            sequence_template="kpl",
            bo=int(row.bo) if hasattr(row, "bo") else 7,
            game_index=int(row.game_no),
            series_score_blue=blue_score,
            series_score_red=red_score,
            blue_used=set(used.get(blue_team, set())),
            red_used=set(used.get(red_team, set())),
        )
        bids = {"blue": 0, "red": 0}
        pids = {"blue": 0, "red": 0}
        game_samples: list[Sample] = []
        for action, side in state.sequence:
            if action == "ban":
                arr, idx = (blue_bans, red_bans), bids
            else:
                arr, idx = (blue_picks, red_picks), pids
            if side == "blue":
                heroes = arr[0]
            else:
                heroes = arr[1]
            if idx[side] >= len(heroes):
                return [], f"missing_{action}_{side}"
            hid = heroes[idx[side]]
            idx[side] += 1
            if int(hid) == LEGACY_ID:
                state.skip()
                continue
            pos = hero_pos.get(hid)
            if pos is None:
                return [], "hero_not_in_table"
            if not state.is_legal(pos):
                return [], "illegal_or_global_bp"
            obs = state.observe()
            phase = state._phase_index()
            hf = obs.hero_features
            binary = np.concatenate([hf[:, :7], hf[:, 9:15]], axis=1).T.astype(np.uint8)
            game_samples.append(
                Sample(
                    binary=binary,
                    gf=obs.global_features.astype(np.float16),
                    mask=obs.mask.astype(bool),
                    action=pos,
                    kind=action,
                    phase=phase,
                    side=side,
                    game_no=int(row.game_no),
                    series_id=str(row.match_id),
                    own_team_id=str(row.blue_team_id if side == "blue" else row.red_team_id),
                    opp_team_id=str(row.red_team_id if side == "blue" else row.blue_team_id),
                    weight=float(getattr(row, "sample_weight", 1.0) or 1.0),
                )
            )
            state.apply(pos)
        if not state.done:
            return [], "incomplete"
        out.extend(game_samples)
        used.setdefault(blue_team, set()).update(blue_picks)
        used.setdefault(red_team, set()).update(red_picks)
    return out, None


def extract(
    games: pd.DataFrame,
    table: HeroTable,
) -> tuple[list[Sample], dict]:
    hero_pos = {hid: i for i, hid in enumerate(table.hero_ids)}
    samples: list[Sample] = []
    issues: dict[str, int] = {}
    series_ok = 0
    for _, series in games.groupby("match_id", sort=False):
        seq, err = replay_series(series, table, hero_pos)
        if err:
            issues[err] = issues.get(err, 0) + 1
            continue
        series_ok += 1
        samples.extend(seq)
    return samples, {
        "series": int(games["match_id"].nunique()),
        "series_ok": series_ok,
        "games": int(len(games)),
        "samples": len(samples),
        "issues": issues,
    }


def to_tensors(samples: list[Sample], table: HeroTable) -> dict:
    return {
        "binary": torch.as_tensor(np.stack([s.binary for s in samples]), dtype=torch.uint8),
        "gf": torch.as_tensor(np.stack([s.gf for s in samples]), dtype=torch.float16),
        "mask": torch.as_tensor(np.stack([s.mask for s in samples]), dtype=torch.bool),
        "actions": torch.as_tensor([s.action for s in samples], dtype=torch.long),
        "weights": torch.as_tensor([s.weight for s in samples], dtype=torch.float32),
        "meta_pick": torch.as_tensor(table.meta_pick_rate, dtype=torch.float32),
        "meta_ban": torch.as_tensor(table.meta_ban_rate, dtype=torch.float32),
        "roles": torch.as_tensor(table.role_onehot, dtype=torch.float32),
        "kinds": [s.kind for s in samples],
        "phases": [s.phase for s in samples],
        "game_no": [s.game_no for s in samples],
        "own_team_ids": [s.own_team_id for s in samples],
        "opp_team_ids": [s.opp_team_id for s in samples],
    }


def batch_features(data: dict, idx) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Expand compact samples into the dense (B, H, 15) observation."""
    binary = data["binary"][idx].float()  # (B, 13, H)
    b, _, h = binary.shape
    hf = torch.zeros((b, h, 15), dtype=torch.float32)
    hf[:, :, :7] = binary[:, :7, :].permute(0, 2, 1)
    hf[:, :, 9:15] = binary[:, 7:, :].permute(0, 2, 1)
    hf[:, :, 7] = data["meta_pick"].unsqueeze(0)
    hf[:, :, 8] = data["meta_ban"].unsqueeze(0)
    hf[:, :, 9:15] = data["roles"].unsqueeze(0)
    gf = data["gf"][idx].float()
    mask = data["mask"][idx]
    return hf, gf, mask


def masked_log_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return F.log_softmax(scores.masked_fill(~mask, -1e9), dim=-1)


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


def frequency_metrics(train_games: pd.DataFrame, hero_ids: list[int], data: dict) -> dict:
    pick = pd.concat(
        [train_games.explode("picks_blue")["picks_blue"], train_games.explode("picks_red")["picks_red"]]
    ).value_counts()
    ban = pd.concat(
        [train_games.explode("bans_blue")["bans_blue"], train_games.explode("bans_red")["bans_red"]]
    ).value_counts()
    counts = {
        "pick": np.log1p(np.array([pick.get(h, 0) for h in hero_ids], dtype=np.float32)),
        "ban": np.log1p(np.array([ban.get(h, 0) for h in hero_ids], dtype=np.float32)),
    }
    score_t = torch.as_tensor(np.stack([counts[k] for k in data["kinds"]]), dtype=torch.float32)
    return rank_metrics(masked_log_softmax(score_t, data["mask"]), data["actions"])


def meta_metrics(data: dict) -> dict:
    scores = []
    n = len(data["actions"])
    with torch.no_grad():
        for start in range(0, n, 512):
            idx = slice(start, min(start + 512, n))
            b = len(data["actions"][idx])
            meta_pick = data["meta_pick"].unsqueeze(0).expand(b, -1)
            meta_ban = data["meta_ban"].unsqueeze(0).expand(b, -1)
            roles = data["roles"].unsqueeze(0).expand(b, -1, -1)
            own_pick = data["binary"][idx, 1, :].float()
            role_counts = torch.einsum("nh,nhr->nr", own_pick, roles)
            need = torch.clamp(1.0 - role_counts, 0.0, 1.0)
            hero_need = torch.einsum("nhr,nr->nh", roles, need)
            action_pick = data["gf"][idx, 1].float().unsqueeze(1)
            scores.append(
                torch.where(
                    action_pick > 0.5,
                    meta_pick + 0.6 * hero_need,
                    meta_ban + 0.35 * meta_pick,
                )
            )
    score_t = torch.cat(scores, dim=0)
    return rank_metrics(masked_log_softmax(score_t, data["mask"]), data["actions"])


def subset_metrics(log_probs: torch.Tensor, data: dict, key: str, value) -> dict:
    idx = [i for i, v in enumerate(data[key]) if v == value]
    if not idx:
        return {"n": 0}
    idx_t = torch.as_tensor(idx, dtype=torch.long)
    return rank_metrics(log_probs[idx_t], data["actions"][idx_t])


def train_bc(
    train_data: dict,
    val_data: dict,
    n_heroes: int,
    epochs: int,
    lr: float,
    seed: int,
    hidden: int,
    dropout: float,
    batch_size: int,
    out_dir: Path,
    resume: bool = False,
    weighted: bool = False,
) -> tuple[DraftPolicy, dict]:
    torch.manual_seed(seed)
    policy = DraftPolicy(
        PolicyConfig(
            n_heroes=n_heroes,
            use_prior=False,
            d_hero=16,
            d_hidden=hidden,
            n_layers=2,
            dropout=dropout,
        )
    )
    torch.nn.init.orthogonal_(policy.logit_head.weight, gain=1.0)
    torch.nn.init.zeros_(policy.logit_head.bias)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_data["actions"])
    best = {"val_log_loss": float("inf"), "epoch": 0, "state": None}
    patience = 30
    bad = 0
    history: list[dict] = []
    start_epoch = 1
    ckpt = out_dir / "bc_last.pt"
    if resume and ckpt.exists():
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        policy.load_state_dict(payload["state_dict"])
        opt.load_state_dict(payload["optimizer"])
        start_epoch = int(payload["epoch"]) + 1
        best = payload["best"]
        history = payload.get("history", [])
        bad = int(payload.get("bad", 0))
        print(f"[bc] resumed from epoch {start_epoch - 1} ({ckpt})", flush=True)
    for epoch in range(start_epoch, epochs + 1):
        policy.train()
        perm = torch.randperm(n)
        total = 0.0
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            hf, gf, mask = batch_features(train_data, idx)
            logits, _ = policy(hf, gf, mask)
            if weighted:
                losses = F.cross_entropy(logits, train_data["actions"][idx], reduction="none")
                w = train_data["weights"][idx]
                loss = (losses * w).sum() / w.sum().clamp(min=1e-6)
            else:
                loss = F.cross_entropy(logits, train_data["actions"][idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 5.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        policy.eval()
        val_total = 0.0
        val_correct = 0
        with torch.no_grad():
            for start in range(0, len(val_data["actions"]), 256):
                idx = torch.arange(start, min(start + 256, len(val_data["actions"])))
                hf, gf, mask = batch_features(val_data, idx)
                logits, _ = policy(hf, gf, mask)
                val_total += float(F.cross_entropy(logits, val_data["actions"][idx])) * len(idx)
                val_correct += int((logits.argmax(dim=-1) == val_data["actions"][idx]).sum())
            val_loss = val_total / len(val_data["actions"])
            val_top1 = val_correct / len(val_data["actions"])
        if epoch % 10 == 0 or epoch == 1:
            print(
                f"[bc] epoch {epoch:4d} train_loss={total / n:.4f} "
                f"val_loss={val_loss:.4f} val_top1={val_top1:.3f}",
                flush=True,
            )
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val_loss, "val_top1": val_top1})
        early = False
        if val_loss < best["val_log_loss"] - 1e-5:
            best = {
                "val_log_loss": val_loss,
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in policy.state_dict().items()},
            }
            bad = 0
        else:
            bad += 1
            early = bad >= patience
        torch.save(
            {
                "epoch": epoch,
                "state_dict": policy.state_dict(),
                "optimizer": opt.state_dict(),
                "best": best,
                "history": history,
                "bad": bad,
            },
            ckpt,
        )
        if early:
            print(f"[bc] early stop at epoch {epoch}", flush=True)
            break
    if best["state"] is not None:
        policy.load_state_dict(best["state"])
    policy.eval()
    return policy, {"best_epoch": best["epoch"], "best_val_loss": best["val_log_loss"], "history": history}


def evaluate(policy: DraftPolicy, data: dict, train_games: pd.DataFrame, hero_ids: list[int]) -> dict:
    logps = []
    n = len(data["actions"])
    with torch.no_grad():
        for start in range(0, n, 256):
            idx = slice(start, min(start + 256, n))
            hf, gf, mask = batch_features(data, idx)
            logits, _ = policy(hf, gf, mask)
            logps.append(F.log_softmax(logits, dim=-1))
    logp = torch.cat(logps, dim=0)
    out = {
        "overall": rank_metrics(logp, data["actions"]),
        "pick": subset_metrics(logp, data, "kinds", "pick"),
        "ban": subset_metrics(logp, data, "kinds", "ban"),
        "ban1": subset_metrics(logp, data, "phases", 0),
        "pick1": subset_metrics(logp, data, "phases", 1),
        "ban2": subset_metrics(logp, data, "phases", 2),
        "pick2": subset_metrics(logp, data, "phases", 3),
        "random": random_metrics(data["mask"]),
        "frequency": frequency_metrics(train_games, hero_ids, data),
        "meta": meta_metrics(data),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=Path, default=GAMES_PARQUET)
    parser.add_argument("--heroes", type=Path, default=HEROES_PARQUET)
    parser.add_argument("--leagues", type=Path, default=LEAGUES_PARQUET)
    parser.add_argument("--test-year", type=int, default=2026)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--hero-space", type=Path, default=Path("data/models/feature_spec_full.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "bc_kpl")
    parser.add_argument("--resume", action="store_true", help="continue from <out>/bc_last.pt")
    parser.add_argument(
        "--full-history",
        action="store_true",
        help="deployment mode: train on all available 5-ban games (no 2026 hold-out)",
    )
    parser.add_argument("--report", type=Path, default=REPORTS_DIR / "bc_kpl_metrics.json")
    parser.add_argument("--weighted", action="store_true", help="use sample_weight column for weighted BC loss")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    df = pd.read_parquet(args.games)
    df = df[(df["ban_count"] == 5) & (df["date"] >= "2024-10-01")].copy()
    leagues = pd.read_parquet(args.leagues)
    if "league_name" in leagues.columns:
        df = df.merge(leagues[["league_id", "league_name"]], on="league_id", how="left")
    df = df.sort_values(["match_id", "game_no"])
    test_start = pd.Timestamp(f"{args.test_year}-01-01")
    if args.full_history:
        train_all = df.copy()
        test = None
    else:
        train_all = df[df["date"] < test_start].copy()
        test = df[df["date"] >= test_start].copy()
        if train_all.empty or test.empty:
            raise SystemExit(f"empty split: train={len(train_all)} test={len(test)}")

    if args.hero_space is not None and args.hero_space.exists():
        hero_ids = sorted(int(h) for h in json.loads(args.hero_space.read_text(encoding="utf-8"))["hero_ids"])
    else:
        hero_ids = sorted(
            set(int(x) for c in ("picks_blue", "picks_red", "bans_blue", "bans_red") for arr in df[c] for x in arr)
        )
    heroes_frame = pd.read_parquet(args.heroes)
    print(
        f"[bc] games total={len(df)} train={len(train_all)} "
        f"test={len(test) if test is not None else 'none (full-history)'} "
        f"series train={train_all.match_id.nunique()} heroes={len(hero_ids)}",
        flush=True,
    )

    # Split by series so global-BP pools never cross train/val.
    series_ids = np.array(sorted(train_all["match_id"].astype(str).unique()))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(series_ids)
    n_val = max(1, int(round(len(series_ids) * args.val_frac)))
    val_ids = set(series_ids[:n_val].tolist())
    train = train_all[~train_all["match_id"].astype(str).isin(val_ids)].copy()
    val = train_all[train_all["match_id"].astype(str).isin(val_ids)].copy()
    table = build_hero_table(hero_ids, train_all if args.full_history else train, heroes_frame)
    print(f"[bc] train series={train.match_id.nunique()} val series={val.match_id.nunique()}", flush=True)

    train_samples, train_issues = extract(train, table)
    val_samples, val_issues = extract(val, table)
    print(f"[bc] replay train={train_issues} val={val_issues}", flush=True)
    if not train_samples or not val_samples:
        raise SystemExit("no valid training drafts")
    train_data = to_tensors(train_samples, table)
    val_data = to_tensors(val_samples, table)
    print(f"[bc] tensors train={len(train_samples)} val={len(val_samples)}", flush=True)
    del train_samples, val_samples
    import gc as _gc

    _gc.collect()

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.out / "hero_meta.npz",
        hero_ids=np.asarray(hero_ids, dtype=np.int64),
        meta_pick=table.meta_pick_rate,
        meta_ban=table.meta_ban_rate,
    )
    policy, info = train_bc(
        train_data, val_data, len(hero_ids), args.epochs, args.lr, args.seed,
        args.hidden, args.dropout, args.batch_size, args.out, args.resume, args.weighted
    )
    policy.save(args.out / "policy_bc.pt")

    # Free training tensors before extracting the hold-out.
    del train_data, val_data
    import gc

    gc.collect()

    if args.full_history:
        metrics = {
            "mode": "deployment_full_history",
            "train_games": int(len(train_all)),
            "train_series": int(train_all["match_id"].nunique()),
            "val_series": int(val["match_id"].nunique()),
            "train_replay": train_issues,
            "val_replay": val_issues,
            "best_epoch": info["best_epoch"],
            "best_val_loss": info["best_val_loss"],
            "history": info["history"],
            "note": "trained on all available 5-ban games; do not use 2026 hold-out metrics for this checkpoint",
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: metrics[k] for k in ("mode", "train_games", "train_series", "val_series", "best_epoch", "best_val_loss")}, ensure_ascii=False, indent=2))
        print(f"[bc] wrote deployment checkpoint {args.out / 'policy_bc.pt'} and {args.report}")
        return

    test_samples, test_issues = extract(test, table)
    print(f"[bc] replay test={test_issues}", flush=True)
    test_data = to_tensors(test_samples, table)
    del test_samples
    import gc as _gc2

    _gc2.collect()
    metrics = evaluate(policy, test_data, train_all, hero_ids)
    metrics["best_epoch"] = info["best_epoch"]
    metrics["best_val_loss"] = info["best_val_loss"]
    metrics["history"] = info["history"]
    metrics["split"] = {
        "test_year": args.test_year,
        "train_games": int(len(train_all)),
        "train_series": int(train_all["match_id"].nunique()),
        "val_series": int(val["match_id"].nunique()),
        "test_games": int(len(test)),
        "test_series": int(test["match_id"].nunique()),
        "train_replay": train_issues,
        "val_replay": val_issues,
        "test_replay": test_issues,
    }
    verdict = "weak"
    best_baseline = max(metrics["frequency"]["top1"], metrics["meta"]["top1"])
    if metrics["overall"]["top1"] > best_baseline + 0.01 and metrics["overall"]["top3"] > 0.45:
        verdict = "strong_prior"
    elif metrics["overall"]["top1"] > best_baseline + 0.01:
        verdict = "usable_prior"
    metrics["verdict"] = verdict

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {
        k: metrics[k]
        for k in ("overall", "pick", "ban", "ban1", "pick1", "ban2", "pick2", "random", "frequency", "meta", "verdict")
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"[bc] wrote {args.out / 'policy_bc.pt'} and {args.report}")


if __name__ == "__main__":
    main()
