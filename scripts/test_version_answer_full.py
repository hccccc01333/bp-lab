"""Version-answer test with EXPANDED coverage (56 heroes vs 16).

Uses data/processed/hero_event_stats.parquet (all position segments).  Same
three-test design as test_version_answer.py, plus a direct comparison of
coverage and signal strength.  Time-separated ban_rate is the valid test.

Outputs: reports/version_answer_full.json / .md
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats as sps  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from kplbp.paths import GAMES_PARQUET, PROCESSED_DIR, REPORTS_DIR  # noqa: E402

STATS = PROCESSED_DIR / "hero_event_stats.parquet"
EVENTS = ["20260001", "20260002", "20260003", "20260004"]
OUT = REPORTS_DIR / "version_answer_full.json"
OUT_MD = REPORTS_DIR / "version_answer_full.md"


def load_stats():
    df = pd.read_parquet(STATS)
    out = {}
    for e, g in df.groupby("event_id"):
        out[str(e)] = {int(r.hero_id): {"name": r.hero_name, "win": float(r.win),
                                        "pick": float(r.pick), "ban": float(r.ban)}
                       for r in g.itertuples(index=False)}
    return out


def side_rows(games, stat):
    rows = []
    for g in games.itertuples(index=False):
        for side, picks in (("blue", g.picks_blue), ("red", g.picks_red)):
            picks = [int(h) for h in picks]
            bs = [stat[h]["ban"] for h in picks if h in stat]
            ws = [stat[h]["win"] for h in picks if h in stat]
            ps = [stat[h]["pick"] for h in picks if h in stat]
            if not bs:
                continue
            rows.append({
                "battle_id": g.battle_id, "league_id": str(g.league_id), "side": side,
                "ban_val": float(np.mean(bs)), "win_val": float(np.mean(ws)),
                "pick_val": float(np.mean(ps)), "n_cov": len(bs),
                "blue": int(side == "blue"),
                "elo": float(g.elo_diff_blue) if side == "blue" else -float(g.elo_diff_blue),
                "won": int(g.blue_win) if side == "blue" else 1 - int(g.blue_win),
                "heroes": picks,
            })
    return pd.DataFrame(rows)


def logit(df, col, controls=("elo", "blue"), n_boot=150, seed=0):
    X = df[[col] + list(controls)].to_numpy(float)
    y = df["won"].to_numpy()
    coef = float(LogisticRegression(max_iter=1000, C=1e6).fit(X, y).coef_[0, 0])
    rng = np.random.default_rng(seed); bs = []; n = len(df)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        try:
            bs.append(LogisticRegression(max_iter=1000, C=1e6).fit(X[idx], y[idx]).coef_[0, 0])
        except Exception:
            pass
    se = float(np.std(bs)) if len(bs) > 10 else float("nan")
    z = coef / se if se and se > 0 else float("nan")
    p = float(math.erfc(abs(z) / math.sqrt(2))) if np.isfinite(z) else float("nan")
    return {"coef": coef, "se": se, "z": float(z), "p": p, "n": int(len(df))}


def main() -> None:
    games = pd.read_parquet(GAMES_PARQUET)
    games = games[games.league_id.astype(str).isin(EVENTS)]
    games = games[games.picks_blue.map(lambda x: len(x) == 5) & games.picks_red.map(lambda x: len(x) == 5)]
    games = games[games.blue_win.notna()]
    st = load_stats()
    print(f"[full] games={len(games)} stat heroes per event=" +
          ", ".join(f"{e}:{len(st.get(e,{}))}" for e in EVENTS), flush=True)

    # forward folds
    parts = []
    for a, b in zip(EVENTS[:-1], EVENTS[1:]):
        g = games[games.league_id.astype(str) == b]
        if a in st and len(g):
            r = side_rows(g, st[a]); r["fold"] = f"{a}->{b}"; parts.append(r)
    pooled = pd.concat(parts, ignore_index=True)
    print(f"[full] pooled side rows={len(pooled)} mean coverage={pooled.n_cov.mean():.2f}/5", flush=True)

    # raw correlations
    r_ban = sps.pearsonr(pooled.ban_val, pooled.won)
    r_win = sps.pearsonr(pooled.win_val, pooled.won)

    # controlled logistic
    c_ban = logit(pooled, "ban_val")
    c_win = logit(pooled, "win_val")
    c_pick = logit(pooled, "pick_val")

    per_fold = []
    for f, grp in pooled.groupby("fold"):
        if len(grp) > 20 and grp.ban_val.std() > 1e-6:
            per_fold.append({"fold": f, **logit(grp, "ban_val")})

    # leave-one-hero-out (top covered)
    hc = {}
    for h in set(h for s in st.values() for h in s):
        hc[h] = int(pooled.heroes.map(lambda hs: h in hs).sum())
    top = sorted(hc, key=hc.get, reverse=True)[:6]
    loo = []
    for h in top:
        sub = pooled[~pooled.heroes.map(lambda hs: h in hs)]
        if len(sub) > 50:
            nm = next((ev[h]["name"] for ev in st.values() if h in ev), str(h))
            loo.append({"hero": h, "name": nm, **logit(sub, "ban_val")})

    # placebo: shuffle ban values among covered heroes within each fold's stat pool
    rng = np.random.default_rng(42)
    pl = []
    for _ in range(200):
        pp = []
        for a, b in zip(EVENTS[:-1], EVENTS[1:]):
            stat = st.get(a, {})
            heroes = list(stat.keys())
            perm = rng.permutation(heroes)
            sh = {h: {**stat[h], "ban": stat[perm[i]]["ban"]} for i, h in enumerate(heroes)}
            g = games[games.league_id.astype(str) == b]
            pp.append(side_rows(g, sh))
        pr = pd.concat(pp, ignore_index=True)
        X = pr[["ban_val", "elo", "blue"]].to_numpy(float)
        pl.append(float(LogisticRegression(max_iter=1000, C=1e6).fit(X, pr.won.to_numpy()).coef_[0, 0]))
    pl = np.array(pl)
    p_p = float((np.abs(pl) >= abs(c_ban["coef"])).mean())

    pooled["bq"] = pd.qcut(pooled.ban_val, 4, labels=False, duplicates="drop")
    quart = pooled.groupby("bq").agg(n=("won", "size"), win=("won", "mean"), ban=("ban_val", "mean")).reset_index()

    result = {
        "coverage": {"heroes_per_event": {e: len(st.get(e, {})) for e in EVENTS},
                     "mean_picks_covered_per_side": float(pooled.n_cov.mean())},
        "raw_ban": {"r": float(r_ban[0]), "p": float(r_ban[1])},
        "raw_win": {"r": float(r_win[0]), "p": float(r_win[1])},
        "controlled_ban": c_ban, "controlled_win": c_win, "controlled_pick": c_pick,
        "per_fold": per_fold,
        "leave_one_out": loo,
        "placebo": {"real": c_ban["coef"], "null_mean": float(pl.mean()),
                    "null_std": float(pl.std()), "p": p_p},
        "quartiles": quart.to_dict("records"),
        "n_side_rows": int(len(pooled)),
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    lines = ["# 版本答案信号：扩大覆盖后重测", "",
             "> 覆盖从 16 → 56 英雄（用全部 position 分段）。时间分离 ban_rate 为真检验。", "",
             f"- 覆盖：每赛事 {result['coverage']['heroes_per_event']}，每侧平均覆盖 {pooled.n_cov.mean():.2f}/5 个 pick", ""]
    lines.append(f"- 原始相关 ban: r={r_ban[0]:+.4f} p={r_ban[1]:.4f}; win: r={r_win[0]:+.4f} p={r_win[1]:.4f}")
    lines += ["", "## 控制 Elo + 蓝方后的 logistic", ""]
    lines.append(f"- ban_val: coef={c_ban['coef']:+.3f} se={c_ban['se']:.3f} p=**{c_ban['p']:.4f}**")
    lines.append(f"- win_val: coef={c_win['coef']:+.3f} p={c_win['p']:.4f}")
    lines.append(f"- pick_val: coef={c_pick['coef']:+.3f} p={c_pick['p']:.4f}")
    lines += ["", "## 逐赛事 folds", ""]
    for r in per_fold:
        lines.append(f"- {r['fold']}: coef={r['coef']:+.3f} p={r['p']:.3f} n={r['n']}")
    lines += ["", "## 留一英雄", ""]
    for r in loo:
        lines.append(f"- drop {r['name']}: coef={r['coef']:+.3f} p={r['p']:.3f} n={r['n']}")
    lines += ["", "## Placebo（200 次打乱）", ""]
    lines.append(f"- 真实={result['placebo']['real']:+.3f}; null 均值={result['placebo']['null_mean']:+.3f}±{result['placebo']['null_std']:.3f}; p=**{result['placebo']['p']:.3f}**")
    lines += ["", "## ban_val 四分位胜率", "", "| 分位 | n | 平均ban | 胜率 |", "|---|---:|---:|---:|"]
    for r in quart.to_dict("records"):
        lines.append(f"| Q{int(r['bq'])+1} | {int(r['n'])} | {r['ban']:.3f} | {r['win']:.3f} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"controlled_ban": c_ban, "placebo_p": p_p, "per_fold": per_fold,
                      "quartiles": quart.to_dict("records")}, ensure_ascii=False, indent=2, default=float), flush=True)


if __name__ == "__main__":
    main()
