"""dev5: high-power replication of cross-game (fearless draft) resource value.

Protocol: docs/dev5_resource_value_prereg.md (written before any result here).

The hero-strength regressor is built ONLY from the local KPL archive, using a
strict `date < series_date` window, so the 91m snapshot leak that invalidated
dev1's +0.0308 cannot recur.  All 2,571 series / 9,857 games are usable.

Usage:
    python -I scripts/dev5_resource_value_power.py --audit
    python -I scripts/dev5_resource_value_power.py --run
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAMES = ROOT / "data/processed/games.parquet"
SPEC = ROOT / "data/models/feature_spec_full.json"
OUT = ROOT / "reports/dev5_resource_value_power.json"
OUT_MD = ROOT / "reports/dev5_resource_value_power.md"

WINDOW_DAYS = 90
SHRINK = 20.0
COLS = ["budget", "elo", "blue", "game_index", "score_diff", "prev_win"]
NAMES = ["budget_z", "elo_100", "blue_is_team1", "game_index",
         "score_diff", "prev_game_win1"]


def hero_ids() -> list[int]:
    return sorted(int(h) for h in json.loads(SPEC.read_text(encoding="utf-8"))["hero_ids"])


def asof_strengths(games: pd.DataFrame, hids: list[int]) -> tuple[np.ndarray, np.ndarray, pd.Series]:
    """(n_series, n_heroes) presence and win-rate matrices, strictly past-only."""
    pos = {h: i for i, h in enumerate(hids)}
    nh = len(hids)
    g = games.copy()
    g["date"] = pd.to_datetime(g["date"])

    # ---- daily aggregates over picks+bans and pick outcomes ----
    dates_all = np.sort(g["date"].unique())
    didx = {d: i for i, d in enumerate(dates_all)}
    nd = len(dates_all)
    pres = np.zeros((nd, nh), dtype=float)
    wins = np.zeros((nd, nh), dtype=float)
    apps = np.zeros((nd, nh), dtype=float)

    for rec in g.itertuples(index=False):
        di = didx[rec.date]
        for side in ("picks_blue", "picks_red"):
            for h in getattr(rec, side):
                j = pos.get(int(h))
                if j is not None:
                    pres[di, j] += 1.0
        for side, won in (("picks_blue", int(rec.blue_win)),
                          ("picks_red", 1 - int(rec.blue_win))):
            for h in getattr(rec, side):
                j = pos.get(int(h))
                if j is not None:
                    apps[di, j] += 1.0
                    wins[di, j] += won

    csum_p = np.vstack([np.zeros(nh), np.cumsum(pres, axis=0)])
    csum_w = np.vstack([np.zeros(nh), np.cumsum(wins, axis=0)])
    csum_a = np.vstack([np.zeros(nh), np.cumsum(apps, axis=0)])
    day_num = dates_all.astype("datetime64[D]").astype(int)

    series_id = g["match_id"].drop_duplicates().tolist()
    sdate = g.groupby("match_id")["date"].first().reindex(series_id)
    P = np.empty((len(series_id), nh), dtype=float)
    W = np.empty((len(series_id), nh), dtype=float)
    for i, d in enumerate(sdate):
        dn = np.datetime64(d, "D").astype(int)
        hi = int(np.searchsorted(day_num, dn, side="left"))  # strictly before D
        lo = int(np.searchsorted(day_num, dn - WINDOW_DAYS, side="left"))
        cp = csum_p[hi] - csum_p[lo]
        cw = csum_w[hi] - csum_w[lo]
        ca = csum_a[hi] - csum_a[lo]
        # shrink presence toward a flat prior, win rate toward 0.5
        P[i] = (cp + 1.0) / (cp.sum() + nh)
        W[i] = (cw + SHRINK * 0.5) / (ca + SHRINK)
    return P, W, pd.Series(sdate.values, index=series_id)


def build_design(games: pd.DataFrame, hids: list[int], P: np.ndarray, W: np.ndarray,
                 sdate: pd.Series, min_year: int = 0, bo: int = 0) -> dict:
    pos = {h: i for i, h in enumerate(hids)}
    nh = len(hids)
    if min_year:
        games = games[games["year"] >= min_year].copy()
    if bo:
        games = games[games["bo"] == bo].copy()
    series_ids = games["match_id"].drop_duplicates().tolist()
    s_pos = {s: i for i, s in enumerate(series_ids)}
    strength = {"presence": P, "winrate": W}

    used: dict[tuple[str, str], set[int]] = defaultdict(set)
    rows = []
    for rec in games.sort_values(["match_id", "game_index"]).itertuples(index=False):
        t1, t2 = rec.team1_id, rec.team2_id
        u1, u2 = used[(rec.match_id, t1)], used[(rec.match_id, t2)]
        m1 = np.ones(nh, dtype=bool)
        m2 = np.ones(nh, dtype=bool)
        for h in u1:
            if h in pos:
                m1[pos[h]] = False
        for h in u2:
            if h in pos:
                m2[pos[h]] = False
        s = s_pos[rec.match_id]
        r = {
            "series": rec.match_id, "s": s, "y": int(rec.team1_win),
            "team1": str(t1), "team2": str(t2),
            "elo": float(rec.elo_diff) / 100.0,
            "blue": 1.0 if rec.blue_is_team1 else 0.0,
            "game_index": float(rec.game_index),
            "score_diff": float(rec.series_score1_before - rec.series_score2_before),
            "prev_win": float(rec.prev_game_win1) if pd.notna(rec.prev_game_win1) else 0.0,
            "prev_win2": (1.0 - float(rec.prev_game_win1)) if pd.notna(rec.prev_game_win1) else 0.0,
            "u1": np.flatnonzero(m1), "u2": np.flatnonzero(m2),
        }
        for name, st in strength.items():
            r[f"budget_{name}"] = float(st[s][m1].sum() - st[s][m2].sum())
        rows.append(r)
        u1.update(int(h) for h in rec.picks_blue if rec.blue_team_id == t1)
        u1.update(int(h) for h in rec.picks_red if rec.red_team_id == t1)
        u2.update(int(h) for h in rec.picks_blue if rec.blue_team_id == t2)
        u2.update(int(h) for h in rec.picks_red if rec.red_team_id == t2)

    df = pd.DataFrame(rows)
    df = df[df["game_index"] >= 2].reset_index(drop=True)
    return {"df": df, "strength": strength, "n_series": len(series_ids),
            "sdate": sdate.reindex(series_ids)}


def within_demean(mat: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = mat.astype(float).copy()
    n_g = int(groups.max()) + 1
    for j in range(out.shape[1]):
        out[:, j] -= np.bincount(groups, weights=out[:, j], minlength=n_g)[groups]
    return out


def fit(y: np.ndarray, X: np.ndarray, groups: np.ndarray, n_g: int,
        boot: int = 0, seed: int = 42, sandwich: bool = True,
        boot_clusters: np.ndarray | None = None) -> dict:
    yd = within_demean(y[:, None], groups)[:, 0]
    Xd = within_demean(X, groups)
    xtx = Xd.T @ Xd
    inv = np.linalg.pinv(xtx)
    beta = inv @ (Xd.T @ yd)
    resid = yd - Xd @ beta
    se = np.full(X.shape[1], np.nan)
    if sandwich:
        meat = np.zeros_like(xtx)
        for g in np.unique(groups):
            m = groups == g
            sg = Xd[m].T @ resid[m]
            meat += np.outer(sg, sg)
        n, k = Xd.shape
        corr = n_g / max(n_g - 1, 1) * (n - 1) / max(n - k, 1)
        cov = corr * inv @ meat @ inv
        se = np.sqrt(np.diag(cov))
    boots = np.empty((boot, len(beta)))
    if boot:
        rng = np.random.default_rng(seed)
        bc = boot_clusters if boot_clusters is not None else groups
        present = np.unique(bc)
        gid = [np.flatnonzero(bc == g) for g in present]
        for b in range(boot):
            pick = rng.integers(0, len(present), len(present))
            idx = np.concatenate([gid[i] for i in pick])
            xb, yb = Xd[idx], yd[idx]
            boots[b] = np.linalg.lstsq(xb.T @ xb, xb.T @ yb, rcond=None)[0]
    return {"beta": beta, "se": se, "boots": boots, "resid": resid,
            "yd": yd, "Xd": Xd, "n": len(y)}


def make_X(df: pd.DataFrame, budget: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b = (budget - budget.mean()) / max(budget.std(), 1e-9)
    arr = np.column_stack([b, df["elo"].to_numpy(float), df["blue"].to_numpy(float),
                           df["game_index"].to_numpy(float), df["score_diff"].to_numpy(float),
                           df["prev_win"].to_numpy(float)])
    return arr, df["s"].to_numpy(int)


def stack_pairs(df: pd.DataFrame, budget: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two rows per game (one per team) so series x team FE is identifiable.

    Row for team2 flips every sign, so beta is the same per-team resource effect.
    Bootstrap clusters stay at series level (both team rows move together).
    """
    b = (budget - budget.mean()) / max(budget.std(), 1e-9)
    n = len(df)
    X = np.empty((2 * n, len(COLS)), dtype=float)
    X[:n, 0] = b
    X[n:, 0] = -b
    for j, col in enumerate(("elo", "blue", "game_index", "score_diff", "prev_win"), start=1):
        v = df[col].to_numpy(float)
        X[:n, j] = v
        X[n:, j] = -v
    X[n:, 3] = df["game_index"].to_numpy(float)  # game index is shared, not flipped
    y = np.concatenate([df["y"].to_numpy(float), 1.0 - df["y"].to_numpy(float)])
    keys = [f"{sid}|{t}" for sid, t in zip(df["series"], df["team1"])] + \
           [f"{sid}|{t}" for sid, t in zip(df["series"], df["team2"])]
    groups = pd.factorize(pd.Series(keys))[0]
    clusters = np.concatenate([df["s"].to_numpy(int), df["s"].to_numpy(int)])
    return y, X, groups, clusters


def budget_from(st: np.ndarray, s: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> np.ndarray:
    return np.array([st[si][a].sum() - st[si][b].sum()
                     for si, a, b in zip(s, u1, u2)], dtype=float)


def audit_power(df, st, n_g, reps=300, seed=7):
    """dev4-style injection: recover known delta with wild cluster residuals."""
    y = df["y"].to_numpy(float)
    X, g = make_X(df, budget_from(st, df["s"].to_numpy(), df["u1"].to_numpy(), df["u2"].to_numpy()))
    base = fit(y, X, g, n_g, boot=0, sandwich=False)
    Xd, yd = base["Xd"], base["yd"]
    X0 = Xd[:, 1:]
    g0 = base["beta"][1:]
    p0 = X0 @ g0
    eps = base["resid"]
    rng = np.random.default_rng(seed)
    present = np.unique(g)
    gid = [np.flatnonzero(g == gg) for gg in present]
    out = {}
    for delta in (0.0, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04):
        det, ratios = 0, []
        for _ in range(reps):
            signs = rng.choice([-1.0, 1.0], size=len(present))
            ysim = p0 + delta * Xd[:, 0] + np.concatenate([np.full(len(idx), signs[i]) * eps[idx]
                                                            for i, idx in enumerate(gid)])
            b = fit(ysim, Xd, g, n_g, boot=0, sandwich=False)["beta"][0]
            ratios.append(b / delta if delta else np.nan)
            if delta == 0:
                det += int(abs(b) >= 0.025)  # Bonferroni alpha 0.025
            else:
                det += int(b > 0 and abs(b) >= 0.025)
        out[str(delta)] = {"detection": det / reps, "recovery": float(np.nanmean(ratios)) if delta else None}
    return out


def run(args) -> None:
    games = pd.read_parquet(GAMES)
    hids = hero_ids()
    P, W, sdate = asof_strengths(games, hids)
    d = build_design(games, hids, P, W, sdate, args.min_year, args.bo)
    df = d["df"]
    s = df["s"].to_numpy(int)
    n_g = d["n_series"]
    y = df["y"].to_numpy(float)
    u1 = np.array([np.asarray(x, dtype=int) for x in df["u1"]], dtype=object)
    u2 = np.array([np.asarray(x, dtype=int) for x in df["u2"]], dtype=object)
    print(f"[data] games={len(df)} series={len(np.unique(s))} heroes={len(hids)} "
          f"window={WINDOW_DAYS}d shrink={SHRINK:g}", flush=True)

    result = {"prereg": "docs/dev5_resource_value_prereg.md",
              "data": {"n_games": len(df), "n_series_used": int(len(np.unique(s))),
                       "n_series_all": n_g, "window_days": WINDOW_DAYS, "shrink": SHRINK,
                       "min_year": args.min_year, "bo": args.bo}}
    results = {}
    for metric in ("presence", "winrate"):
        st = d["strength"][metric]
        bud = budget_from(st, s, u1, u2)
        X, g = make_X(df, bud)
        fitres = fit(y, X, g, n_g, boot=args.boot, seed=args.seed)
        beta = float(fitres["beta"][0])
        lo97, hi97 = np.percentile(fitres["boots"][:, 0], [1.25, 98.75])
        lo95, hi95 = np.percentile(fitres["boots"][:, 0], [2.5, 97.5])
        # wild cluster bootstrap p under beta=0
        rng = np.random.default_rng(args.seed + 9)
        present = np.unique(g)
        gid = [np.flatnonzero(g == gg) for gg in present]
        wild = []
        for _ in range(args.wild):
            signs = rng.choice([-1.0, 1.0], size=len(present))
            ysim = np.concatenate([signs[i] * fitres["resid"][idx] for i, idx in enumerate(gid)])
            wild.append(fit(ysim, fitres["Xd"], g, n_g, boot=0, sandwich=False)["beta"][0])
        wild_p = float(np.mean(np.abs(wild) >= abs(beta)))

        # placebos
        rng = np.random.default_rng(args.seed + 1)
        pa = []
        for _ in range(args.placebos):
            perm = rng.permutation(st.shape[1])
            pa.append(fit(y, make_X(df, budget_from(st[:, perm], s, u1, u2))[0],
                          g, n_g, boot=0, sandwich=False)["beta"][0])
        pb = []
        for _ in range(args.placebos):
            bud_r = np.empty(len(df))
            for i, (a, b) in enumerate(zip(u1, u2)):
                h1 = rng.choice(st.shape[1], size=len(a), replace=False)
                h2 = rng.choice(st.shape[1], size=len(b), replace=False)
                bud_r[i] = st[s[i]][h1].sum() - st[s[i]][h2].sum()
            pb.append(fit(y, make_X(df, bud_r)[0], g, n_g, boot=0, sandwich=False)["beta"][0])
        pa, pb = np.asarray(pa), np.asarray(pb)

        # split half by actual series date (median split of series, not games)
        srank = pd.Series(np.arange(d["n_series"]), index=d["sdate"].sort_values().index)
        s_order = df["series"].map(srank).to_numpy(int)
        cutoff = int(np.nanmedian(s_order))
        halves = []
        for sub in (np.flatnonzero(s_order <= cutoff), np.flatnonzero(s_order > cutoff)):
            sg = np.unique(g[sub])
            gg = np.searchsorted(sg, g[sub])
            halves.append(float(fit(y[sub], fitres["Xd"][sub], gg, len(sg),
                                    boot=0, sandwich=False)["beta"][0]))

        # robustness: stacked two-team design with series x team FE
        ys, Xs, gs, cs = stack_pairs(df, bud)
        rt = fit(ys, Xs, gs, int(gs.max()) + 1, boot=args.boot,
                 seed=args.seed, boot_clusters=cs)
        lo_t, hi_t = np.percentile(rt["boots"][:, 0], [2.5, 97.5])
        lo_t97, hi_t97 = np.percentile(rt["boots"][:, 0], [1.25, 98.75])

        # power audit on this exact design
        power = audit_power(df, st, n_g, args.reps, args.seed + 3) if args.audit else {}

        results[metric] = {
            "beta": beta, "cluster_se": float(fitres["se"][0]),
            "boot95": [float(lo95), float(hi95)], "boot97_5": [float(lo97), float(hi97)],
            "wild_p": wild_p,
            "placebo_A": {"mean": float(pa.mean()), "q025": float(np.percentile(pa, 2.5)),
                          "q975": float(np.percentile(pa, 97.5)),
                          "p": float(np.mean(np.abs(pa) >= abs(beta)))},
            "placebo_B": {"mean": float(pb.mean()), "q025": float(np.percentile(pb, 2.5)),
                          "q975": float(np.percentile(pb, 97.5)),
                          "p": float(np.mean(np.abs(pb) >= abs(beta)))},
            "split_half_beta": halves,
            "team_fe": {"beta": float(rt["beta"][0]), "boot95": [float(lo_t), float(hi_t)],
                        "boot97_5": [float(lo_t97), float(hi_t97)]},
            "controls": {nm: float(b) for nm, b in zip(NAMES[1:], fitres["beta"][1:])},
            "power": power,
        }
        print(f"[{metric}] beta={beta:+.5f} clusterSE={fitres['se'][0]:.5f} "
              f"CI97.5=[{lo97:+.5f},{hi97:+.5f}] wild_p={wild_p:.3f} "
              f"placebo p={results[metric]['placebo_A']['p']:.3f}/{results[metric]['placebo_B']['p']:.3f} "
              f"split={halves[0]:+.4f}/{halves[1]:+.4f}", flush=True)
        if args.verbose:
            print(f"    controls: {results[metric]['controls']}")
            if power:
                print(f"    power: {power}")

    # ---- verdict, locked by prereg ----
    p = results["presence"]
    lo, hi = p["boot97_5"]
    if lo > 0 and p["beta"] > 0 and p["placebo_A"]["p"] < 0.05 and p["placebo_B"]["p"] < 0.05 \
            and min(p["split_half_beta"]) > 0:
        verdict = "POSITIVE"
    elif hi < 0.015:
        verdict = "DEFINITIVE_NEGATIVE_1.5pp"
    else:
        # prereg §4: one pre-declared variance-reduction spec, same CI rule
        lo2, hi2 = p["team_fe"]["boot97_5"]
        result["variance_reduction_triggered"] = True
        if hi2 < 0.015:
            verdict = "DEFINITIVE_NEGATIVE_1.5pp_VR"
        elif lo2 > 0 and p["team_fe"]["beta"] > 0:
            verdict = "POSITIVE_VR"
        else:
            verdict = "UNRESOLVED_FINAL_BOUND"
    result["results"] = results
    result["verdict"] = verdict
    result["threshold_pp"] = 0.015
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# dev5：跨局资源价值的高功效复核", "",
        f"样本：{len(df)} 局 / {len(np.unique(s))} 系列；强度来自本地 KPL 归档 "
        f"{WINDOW_DAYS} 天严格过去窗口（无 91m 泄漏）。预注册：`docs/dev5_resource_value_prereg.md`。", "",
        "| 指标 | β/SD | cluster SE | 95% CI | 97.5% CI（判定用） | wild p | 安慰剂 A/B p | 前后半 β |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for metric, r in results.items():
        lines.append(
            f"| {metric} | {r['beta']:+.4f} | {r['cluster_se']:.4f} | "
            f"[{r['boot95'][0]:+.4f},{r['boot95'][1]:+.4f}] | "
            f"[{r['boot97_5'][0]:+.4f},{r['boot97_5'][1]:+.4f}] | {r['wild_p']:.3f} | "
            f"{r['placebo_A']['p']:.3f}/{r['placebo_B']['p']:.3f} | "
            f"{r['split_half_beta'][0]:+.4f}/{r['split_half_beta'][1]:+.4f} |")
    lines += ["", "方差缩减规格（两队在同系列各占一行 + 系列×队 FE，按系列聚类）：", ""]
    for metric, r in results.items():
        t = r["team_fe"]
        lines.append(f"- {metric}: β={t['beta']:+.4f}, 95% [{t['boot95'][0]:+.4f},{t['boot95'][1]:+.4f}], "
                     f"97.5% [{t['boot97_5'][0]:+.4f},{t['boot97_5'][1]:+.4f}]")
    lines += ["", f"**判定：{verdict}**", ""]
    if "power" in p:
        lines.append("功效审计（δ → 检出率 / 恢复率）：")
        for delta, v in p["power"].items():
            lines.append(f"- δ={delta}: {v['detection']:.2f} / "
                         f"{('%.2f' % v['recovery']) if v['recovery'] is not None else '—'}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[verdict] {verdict}\n[out] {OUT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true", help="run injection power audit")
    ap.add_argument("--run", action="store_true", help="run main estimation")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--wild", type=int, default=500)
    ap.add_argument("--placebos", type=int, default=300)
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-year", type=int, default=0)
    ap.add_argument("--bo", type=int, default=0)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if not args.audit and not args.run:
        args.audit = args.run = True
    if args.run:
        run(args)


if __name__ == "__main__":
    main()
