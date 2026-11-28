"""角色级体系模型：把英雄对聚合成能力/角色组合，验证"体系"是否有可测信号。

用户想法：pick 的本质是搭配、是体系——不应按 8778 个英雄对硬统计（每对 n≈18），
而应按角色/能力聚合成少量参数，让 3000 局能估出来。

模型分层对比（CV AUC，同一批 2959 局巅峰赛）：
  L0  英雄强度          133 维
  L1  +能力画像         19 维线性（5 人能力向量求和，双方差分）
  L2  +角色 multiset    5 维（每个分路几个）
  L3  +角色对协同       15 维（同队两角色共现，双方差分）—— "体系"
  L4  +能力对交互       171 维（cap_i * cap_j，强收缩）—— 细粒度体系

再输出：给定我方已有阵容，每个候选英雄的边际 pick 增益；以及 ban 反事实。
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
LB, DS, L7, AI = 525, 509, 112, 155  # 鲁班大师 盾山 鲁班七号 艾琳


def load_games(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    p = p[p.kind == "pick"].copy()
    recs = []
    for ts, g in p.groupby("battle_ts"):
        b = sorted(set(int(x) for x in g[g.team == "blue"].hero_id))
        r = sorted(set(int(x) for x in g[g.team == "red"].hero_id))
        wc = g.winCamp.dropna()
        if len(b) != 5 or len(r) != 5 or (set(b) & set(r)) or wc.empty:
            continue
        recs.append({"blue": b, "red": r, "y": int(float(wc.iloc[0]) == 1.0)})
    return pd.DataFrame(recs)


def build_cap_map(cap_csv: Path):
    c = pd.read_csv(cap_csv)
    caps = [col for col in c.columns if col not in ("hero_id", "hero_name", "default_role", "default_style")]
    cap_map, role_map, style_map = {}, {}, {}
    for _, row in c.iterrows():
        hid = int(row["hero_id"])
        cap_map[hid] = np.array([float(row[k]) for k in caps], dtype=float)
        role_map[hid] = str(row["default_role"])
        style_map[hid] = str(row["default_style"])
    roles = sorted(set(role_map.values()))
    return cap_map, role_map, style_map, caps, roles


def role_vec(heroes, role_map, roles):
    v = np.zeros(len(roles), dtype=float)
    for h in heroes:
        if h in role_map:
            v[roles.index(role_map[h])] += 1.0
    return v


def cap_profile(heroes, cap_map, ncap):
    v = np.zeros(ncap, dtype=float)
    for h in heroes:
        if h in cap_map:
            v += cap_map[h]
    return v / 5.0


def role_pairs(heroes, role_map, roles):
    v = np.zeros(len(roles) * (len(roles) + 1) // 2, dtype=float)
    idx = {}
    k = 0
    for i in range(len(roles)):
        for j in range(i, len(roles)):
            idx[(i, j)] = k; k += 1
    from itertools import combinations
    for x, y in combinations(heroes, 2):
        if x in role_map and y in role_map:
            a, b = roles.index(role_map[x]), roles.index(role_map[y])
            v[idx[(min(a, b), max(a, b))]] += 1.0
    return v


def cap_pairs(heroes, cap_map, ncap):
    from itertools import combinations
    v = np.zeros(ncap * (ncap - 1) // 2, dtype=float)
    k = 0
    for i in range(ncap):
        for j in range(i + 1, ncap):
            s = 0.0
            for h in heroes:
                if h in cap_map:
                    a = cap_map[h]
                    s += a[i] * a[j]
            v[k] = s / 5.0
            k += 1
    return v


def team_diff(b, r, fn):
    return fn(b) - fn(r)


def make_features(games, cap_map, role_map, caps, roles):
    ncap = len(caps)
    parts = {}
    parts["hero"] = np.zeros((len(games), 0))
    # L0 hero strength one-hot (signed)
    allh = sorted({h for l in games.blue for h in l} | {h for l in games.red for h in l})
    hidx = {h: i for i, h in enumerate(allh)}
    H = np.zeros((len(games), len(allh)))
    for i, row in enumerate(games.itertuples(index=False)):
        for h in row.blue: H[i, hidx[h]] += 1.0
        for h in row.red: H[i, hidx[h]] -= 1.0
    parts["hero"] = H

    parts["cap"] = np.array([team_diff(row.blue, row.red, lambda t: cap_profile(t, cap_map, ncap))
                             for row in games.itertuples(index=False)])
    parts["role"] = np.array([team_diff(row.blue, row.red, lambda t: role_vec(t, role_map, roles))
                              for row in games.itertuples(index=False)])
    parts["rolepair"] = np.array([team_diff(row.blue, row.red, lambda t: role_pairs(t, role_map, roles))
                                  for row in games.itertuples(index=False)])
    parts["cappair"] = np.array([team_diff(row.blue, row.red, lambda t: cap_pairs(t, cap_map, ncap))
                                 for row in games.itertuples(index=False)])
    return parts, allh, hidx


def cv_auc(X, y, C, folds=4, seed=0):
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = np.zeros(len(y))
    for tr, te in kf.split(X):
        m = LogisticRegression(C=C, solver="liblinear", max_iter=1000)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict_proba(X[te])[:, 1]
    return round(float(roc_auc_score(y, preds)), 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bp", type=Path, default=ROOT / "data/processed/player_bp_peak.parquet")
    ap.add_argument("--caps", type=Path, default=ROOT / "data/kb/hero_capabilities_133.csv")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/peak_style_combo.json")
    args = ap.parse_args()

    games = load_games(args.bp)
    cap_map, role_map, style_map, caps, roles = build_cap_map(args.caps)
    print(f"[data] games={len(games)} caps={len(caps)} roles={len(roles)}")

    parts, allh, hidx = make_features(games, cap_map, role_map, caps, roles)
    y = games.y.values

    # 逐层加特征，Cap 缩放控制收缩
    layers = [
        ("L0_hero_strength", [( "hero", 1.0 )], 0.05),
        ("L1_+cap_profile",   [("hero", 1.0), ("cap", 0.5)], 0.05),
        ("L2_+role_count",    [("hero", 1.0), ("cap", 0.5), ("role", 0.5)], 0.05),
        ("L3_+role_pairs",    [("hero", 1.0), ("cap", 0.5), ("role", 0.5), ("rolepair", 0.5)], 0.05),
        ("L4_+cap_pairs",     [("hero", 1.0), ("cap", 0.5), ("role", 0.5), ("rolepair", 0.5), ("cappair", 0.2)], 0.05),
        # 单独体系特征（无英雄强度）：检验体系是否有独立信号，排除与 one-hot 共线被正则压没
        ("ONLY_rolepairs", [("rolepair", 1.0)], 0.05),
        ("ONLY_cappairs",  [("cappair", 1.0)], 0.05),
        ("ONLY_role_count",[("role", 1.0)], 0.05),
        ("ONLY_cap_profile",[("cap", 1.0)], 0.05),
    ]
    report = {"n_games": len(games), "layers": {}}
    for name, spec, C in layers:
        blocks = [parts[k] * s for k, s in spec]
        X = np.hstack(blocks)
        auc = cv_auc(X, y, C)
        report["layers"][name] = {"auc": auc, "n_features": int(X.shape[1])}
        print(f"[{name}] AUC={auc}  dim={X.shape[1]}")

    # 边际 pick 增益 demo：用 L3 体系模型，固定双方已有 pick，逐个候选
    spec = [("hero", 1.0), ("cap", 0.5), ("role", 0.5), ("rolepair", 0.5)]
    X = np.hstack([parts[k] * s for k, s in spec])
    full = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(X, y)

    def feat_vec(blue, red):
        d = {
            "hero": np.zeros(len(allh)),
            "cap": team_diff(blue, red, lambda t: cap_profile(t, cap_map, len(caps))),
            "role": team_diff(blue, red, lambda t: role_vec(t, role_map, roles)),
            "rolepair": team_diff(blue, red, lambda t: role_pairs(t, role_map, roles)),
        }
        for h in blue:
            if h in hidx: d["hero"][hidx[h]] += 1.0
        for h in red:
            if h in hidx: d["hero"][hidx[h]] -= 1.0
        return np.hstack([d[k] * s for k, s in spec]).reshape(1, -1)

    def predict(blue, red):
        return float(full.predict_proba(feat_vec(blue, red))[0, 1])

    demo = {}
    contexts = [
        ("我方空阵容 vs 盾山", [], [DS]),
        ("我方鲁班大师 vs 盾山", [LB], [DS]),
        ("我方鲁班大师+鲁班七号 vs 盾山+艾琳", [LB, L7], [DS, AI]),
    ]
    for label, b, r in contexts:
        base = predict(b, r)
        best = sorted(
            [(h, predict(b + [h], r) - base) for h in allh if h not in b + r],
            key=lambda x: -x[1],
        )
        demo[label] = {
            "base_p": round(base, 4),
            "top3_pick_gain": [{"hero": h, "gain_pp": round(g * 100, 2)} for h, g in best[:3]],
        }
    report["marginal_pick_demo"] = demo

    # ban 反事实：对手本会拿盾山；换成同分路强度最高的可用英雄
    st = {}
    for h in allh:
        # 用 L0 系数近似强度
        pass
    l0 = LogisticRegression(C=0.05, solver="liblinear", max_iter=1000).fit(parts["hero"], y)
    strength = {h: float(l0.coef_[0, hidx[h]]) for h in allh}
    ds_role = role_map.get(DS)
    alts = [h for h in allh if h != DS and role_map.get(h) == ds_role and h not in (LB, L7)]
    alt = max(alts, key=lambda h: strength[h]) if alts else None
    report["ban_counterfactual"] = {
        "assumption": "对手本会拿盾山；被 ban 后换成同分路强度最高的可用英雄",
        "ds_role": ds_role,
        "alt_hero": alt,
        "p_if_opp_has_DS": round(predict([LB, L7], [DS, AI]), 4) if AI in allh else None,
        "p_if_opp_has_alt": round(predict([LB, L7], [alt, AI]), 4) if alt and AI in allh else None,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
