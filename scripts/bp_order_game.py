"""序位博弈：pick 的顺序本身有没有规律、有没有收益？

零猫教练理论明确承认没写「顶级逻辑」里的 Ban 位诱导与序位博弈。
历史 match JSON 的 bp_list 带完整顺序，这里直接测：
  1. 首 pick / 末 pick 的分工是否集中（对同一阵容多重集的边际零模型）
  2. 每种分工的「典型出手顺序」
  3. 「发动机位早出」是否赢更多
  4. 有序序列 vs 无序多重集 对胜负的预测力差（order 是否有增量信息）

Usage: python scripts/bp_order_game.py
"""
from __future__ import annotations
import os

import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
HISTORY = Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/history"
OUT = ROOT / "reports/bp_order_game.json"
ENGINE = {"战边", "坦边", "刺野", "战野", "坦野", "法核", "工具人"}
CHASSIS = {"呆射", "游射", "开团辅", "保护辅", "功能辅"}


def main() -> None:
    smap = {int(r.hero_id): str(r.train_style)
            for r in pd.read_csv(ROOT / "data/kb/hero_roles_133.csv").itertuples()}
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    blue_of = {(str(r.match_id), int(r.game_no)): int(r.blue_team_id)
               for r in games.itertuples(index=False) if r.ban_count == 5}
    dates = {str(r.match_id): str(r.date)[:10] for r in games.itertuples(index=False)}

    files = [f for f in glob.glob(str(HISTORY / "**" / "*.json"), recursive=True) if "matches" in f]
    rows = []
    for f in files:
        try:
            d = json.loads(Path(f).read_text(encoding="utf-8"))
        except Exception:
            continue
        mid = str(d.get("match", {}).get("match_id", ""))
        if dates.get(mid, "") < "2024-10-01":
            continue
        c1 = str(d["match"]["camp1"]["team_id"])
        for b in d.get("battles", []):
            bp = b.get("bp_list", [])
            if not bp:
                continue
            seq = int(b.get("battle_seq", 0))
            bt = blue_of.get((mid, seq))
            if bt is None:
                continue
            blue_camp = 1 if c1 == str(bt) else 2
            picks = {1: [], 2: []}
            for step in bp:
                if int(step.get("is_ban_or_pick", 0)) == 1:
                    picks[int(step.get("camp", 1))].append(
                        smap.get(int(step.get("hero_id", 0)), "?"))
            wc = int(b.get("win_camp", 0))
            for camp in (1, 2):
                st = picks[camp]
                if len(st) != 5:
                    continue
                rows.append({"mid": mid, "seq": seq, "side": "blue" if camp == blue_camp else "red",
                             "win": float(wc == camp), "styles": tuple(st),
                             "first": st[0], "last": st[4],
                             "engine_pos": float(np.mean([i for i, s in enumerate(st) if s in ENGINE]))
                                           if any(s in ENGINE for s in st) else np.nan,
                             "chassis_pos": float(np.mean([i for i, s in enumerate(st) if s in CHASSIS]))
                                            if any(s in CHASSIS for s in st) else np.nan})
    df = pd.DataFrame(rows)
    print(f"[order] side-games={len(df)}")

    # 1. first / last pick concentration vs a marginal null from the same multisets
    for col in ("first", "last"):
        obs = Counter(df[col])
        n = len(df)
        p = np.array(list(obs.values()), float) / n
        h = float(-(p * np.log(p)).sum())
        null = Counter()
        for st in df["styles"]:
            null[np.random.default_rng(hash(st) % 2**32).choice(list(st))] += 1
        pn = np.array(list(null.values()), float) / n
        hn = float(-(pn * np.log(pn)).sum())
        print(f"[order] {col}: distinct={len(obs)} top3={sum(sorted(obs.values(),reverse=True)[:3])/n:.4f} "
              f"entropy={h:.3f} (null from multiset marginals={hn:.3f})")
        print(f"   top: {obs.most_common(6)}")

    # 2. canonical order: mean pick position per style
    pos = {}
    for s in sorted(set(smap.values())):
        v = [i for st in df["styles"] for i, x in enumerate(st) if x == s]
        if v:
            pos[s] = (float(np.mean(v)), len(v))
    print("[order] mean pick position by style (0=first):")
    for s, (m, n) in sorted(pos.items(), key=lambda kv: kv[1][0]):
        print(f"   {s:4s} {m:.2f}  n={n}")

    # 3. engine early vs late
    df["engine_early"] = (df["engine_pos"] <= 1.5).astype(int)
    for v in (0, 1):
        sub = df[df["engine_early"] == v]
        print(f"[order] engine_early={v}: n={len(sub)} win={sub['win'].mean():.4f}")

    # 4. does ORDER add predictive power beyond the multiset?
    styles = sorted(set(smap.values()))
    si = {s: i for i, s in enumerate(styles)}
    X_un = np.zeros((len(df), len(styles)))
    X_or = np.zeros((len(df), 5 * len(styles)))
    for i, st in enumerate(df["styles"]):
        for s in st:
            X_un[i, si[s]] += 1
        for j, s in enumerate(st):
            X_or[i, j * len(styles) + si[s]] = 1
    y = df["win"].to_numpy()
    for name, X in (("multiset", X_un), ("ordered", X_or)):
        skf = StratifiedKFold(5, shuffle=True, random_state=0)
        aucs = []
        for tr, te in skf.split(X, y):
            m = Ridge(alpha=40.0).fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict(X[te])))
        print(f"[order] CV AUC {name}={np.mean(aucs):.4f} ± {np.std(aucs):.4f}")

    payload = {
        "n_side_games": len(df),
        "first_pick": dict(Counter(df["first"]).most_common()),
        "last_pick": dict(Counter(df["last"]).most_common()),
        "mean_position": {s: {"pos": v[0], "n": v[1]} for s, v in pos.items()},
        "engine_early_win": {str(v): {"n": int((df.engine_early == v).sum()),
                                      "win": float(df[df.engine_early == v]["win"].mean())}
                             for v in (0, 1)},
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[order] wrote {OUT}")


if __name__ == "__main__":
    main()
