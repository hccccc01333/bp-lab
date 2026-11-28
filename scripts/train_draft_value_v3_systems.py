"""Draft value v3: add structural/system features on top of v2.

v2 = base (picks + Elo + year) + series state + as-of player block, AUC 0.6045
on 2026-07..11.  This script adds the cheapest structural blocks and measures
their incremental value, one at a time:

    role      per side: 5 role counts, missing-role count, distinct-role count
              (+ side diff)
    cap       per side: sum of 8 core capabilities (KB, 0/1 tags) (+ diff)
    phase     per side: mean 91m scale / mid_curve (+ diff)

Everything is static hero metadata (design tags / current phase snapshot), so
the test is "do structural priors add to a player-conditioned draft model", not
a new label source.  Model stays L2 logistic + Platt; the sample is 604 test
games, so only Brier/log-loss improvements of a few 1e-3 are meaningful.

Usage
-----
    python -I scripts/train_draft_value_v3_systems.py
"""

from __future__ import annotations
import os

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from train_draft_value_v2_players import build_rows, ece  # noqa: E402

RAW = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl"
OUT = ROOT / "reports/draft_value_v3.json"


def load_static(hero_ids: list[int]):
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    roles = ["对抗路", "打野", "中路", "发育路", "游走"]
    caps = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
    core = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]
    caps["hero_id"] = caps["hero_id"].astype(int)
    cap = {int(r.hero_id): np.asarray([float(r[c]) for c in core], dtype=np.float32)
           for _, r in caps.iterrows()}
    phase = np.load(ROOT / "data/processed/91m/phase_prior.npz")
    ph = {int(h): (float(s), float(m)) for h, s, m in zip(phase["hero_ids"], phase["scale_z"], phase["mid_curve_z"])}
    return role, roles, cap, ph


def side_vec(picks, role, roles, cap, ph):
    rc = np.zeros(len(roles), dtype=np.float32)
    for h in picks:
        r = role.get(h)
        if r in roles:
            rc[roles.index(r)] += 1
    missing = float((rc == 0).sum())
    distinct = float((rc > 0).sum())
    caps = np.sum([cap.get(h, np.zeros(8, dtype=np.float32)) for h in picks], axis=0) if picks else np.zeros(8, dtype=np.float32)
    pv = np.mean([ph.get(h, (0.0, 0.0)) for h in picks], axis=0) if picks else np.zeros(2, dtype=np.float32)
    return np.concatenate([rc / 5.0, [missing / 5.0, distinct / 5.0], caps / 5.0, pv])


def main() -> None:
    df, hero_ids, _ = build_rows(RAW, ROOT / "data/processed/games.parquet", ROOT / "data/processed/heroes.parquet", "2026-11-01")
    role, roles, cap, ph = load_static(hero_ids)
    tr = (df["date"] < "2026-01-01").to_numpy()
    va = ((df["date"] >= "2026-01-01") & (df["date"] < "2026-07-01")).to_numpy()
    te = (df["date"] >= "2026-07-01").to_numpy()
    y = df["y"].to_numpy()
    print(f"[split] train={tr.sum()} val={va.sum()} test={te.sum()}", flush=True)

    H = len(hero_ids)
    hidx = {h: i for i, h in enumerate(hero_ids)}
    years = sorted(df["year"].unique()); yi = {v: i for i, v in enumerate(years)}
    rr, cc, vv = [], [], []
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.picks1:
            rr.append(i); cc.append(hidx[h]); vv.append(1.0)
        for h in row.picks2:
            rr.append(i); cc.append(H + hidx[h]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + yi[row.year]); vv.append(1.0)
        rr.append(i); cc.append(2 * H + len(years)); vv.append(row.elo / 400.0)
    base = sparse.csr_matrix((vv, (rr, cc)), shape=(len(df), 2 * H + len(years) + 1))
    series = df[["game_no", "score", "prev"]].to_numpy(dtype=np.float32)
    player = np.asarray(df["player"].tolist(), dtype=np.float32)
    mu, sd = player[tr].mean(0), player[tr].std(0); sd[sd < 1e-6] = 1.0
    player = (player - mu) / sd

    S1 = np.stack([side_vec(list(r.picks1), role, roles, cap, ph) for r in df.itertuples(index=False)])
    S2 = np.stack([side_vec(list(r.picks2), role, roles, cap, ph) for r in df.itertuples(index=False)])
    systems = np.hstack([S1, S2, S1 - S2]).astype(np.float32)
    smu, ssd = systems[tr].mean(0), systems[tr].std(0); ssd[ssd < 1e-6] = 1.0
    systems = (systems - smu) / ssd
    print(f"[systems] dim={systems.shape[1]}", flush=True)

    blocks = {
        "v2": sparse.hstack([base, sparse.csr_matrix(series), sparse.csr_matrix(player)], format="csr"),
        "v2+systems": sparse.hstack([base, sparse.csr_matrix(series), sparse.csr_matrix(player),
                                     sparse.csr_matrix(systems)], format="csr"),
    }
    report = {"split": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())}, "runs": {}}
    preds = {}
    for name, X in blocks.items():
        best = None
        for C in (0.003, 0.01, 0.03, 0.1):
            m = LogisticRegression(C=C, max_iter=4000).fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            a = roc_auc_score(y[va], p)
            if best is None or a > best[0]:
                best = (a, C, m, p)
        _, C, model, p_va = best
        cal = LogisticRegression(max_iter=1000).fit(p_va.reshape(-1, 1), y[va])
        p_te = cal.predict_proba(model.predict_proba(X[te])[:, 1].reshape(-1, 1))[:, 1]
        preds[name] = p_te
        report["runs"][name] = {
            "C": C, "auc": float(roc_auc_score(y[te], p_te)),
            "brier": float(brier_score_loss(y[te], p_te)),
            "log_loss": float(log_loss(y[te], p_te)), "ece": ece(y[te], p_te),
        }
        print(f"[{name:12s}] AUC {report['runs'][name]['auc']:.4f} "
              f"Brier {report['runs'][name]['brier']:.4f} "
              f"LL {report['runs'][name]['log_loss']:.4f} ECE {report['runs'][name]['ece']:.3f}", flush=True)

    rng = np.random.default_rng(0); d = []
    for _ in range(2000):
        idx = rng.integers(0, te.sum(), te.sum())
        if len(np.unique(y[te][idx])) < 2:
            continue
        d.append(roc_auc_score(y[te][idx], preds["v2+systems"][idx]) - roc_auc_score(y[te][idx], preds["v2"][idx]))
    report["paired"] = {"delta": report["runs"]["v2+systems"]["auc"] - report["runs"]["v2"]["auc"],
                        "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}
    print(f"[systems_vs_v2] ΔAUC {report['paired']['delta']*100:+.2f}pp "
          f"CI [{report['paired']['ci95'][0]*100:+.2f},{report['paired']['ci95'][1]*100:+.2f}]", flush=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[out] {OUT}")


if __name__ == "__main__":
    main()
