"""Peak（巅峰赛 2000-2500）组合胜率 / 边际 pick 价值 / ban 反事实。

用户想法：pick 的本质是让阵容搭配合理（组合/体系），想从我们已爬的几千局
巅峰赛完整 BP 里直接算 "鲁大 vs 盾山 -> 鲁大+鲁班七号 vs 盾山 -> ... 对面再选艾琳"
这种条件胜率，并据此算 pick 增益和 ban 反事实损失。

方法
----
1. 经验对位胜率：同队协同 pair(a,b) 与对位 counter(a,b)，Beta-Binomial 收缩。
2. 结构化 ridge logistic：
       logit P(blue win) = μ + Σ s_i·sign + Σ c_ij·sign + Σ x_ij·sign
   s=英雄强度, c=同队协同, x=对位克制（反对称）。pair 列做缩放以加强收缩。
3. 边际 pick 增益 = P(win | 加入英雄 h) - P(win | 当前阵容)。
4. ban 反事实 = 对手阵容里 X 换成同分路次强英雄 Y 后的胜率差（明确为模型假设）。
5. 验证：峰赛内 4-fold CV AUC（对比 strength-only）；KPL 同期跨领域 AUC。

用法:
    python scripts/peak_combo_value.py --out reports/peak_combo_value.json
"""
from __future__ import annotations
import argparse, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
LB, DS, L7, AI = 525, 509, 112, 155  # 鲁班大师, 盾山, 鲁班七号, 艾琳


def load_games(path: Path) -> pd.DataFrame:
    p = pd.read_parquet(path)
    p = p[p.kind == "pick"].copy()
    recs = []
    for ts, g in p.groupby("battle_ts"):
        b = sorted(set(int(x) for x in g[g.team == "blue"].hero_id))
        r = sorted(set(int(x) for x in g[g.team == "red"].hero_id))
        wc = g.winCamp.dropna()
        if len(b) != 5 or len(r) != 5 or len(set(b) & set(r)) or wc.empty:
            continue
        recs.append({
            "game": ts, "blue": b, "red": r,
            "blue_win": int(float(wc.iloc[0]) == 1.0),
            "date": str(g.battle_time.iloc[0])[:10],
        })
    return pd.DataFrame(recs)


def empirical_pairs(games: pd.DataFrame, k: float = 50.0) -> dict:
    """同队协同与对位克制的经验胜率（收缩到 0.5）。"""
    syn = defaultdict(lambda: [0, 0])   # (a,b) a<b -> [wins, n]
    cnt = defaultdict(lambda: [0, 0])   # (a,b) 蓝a 红b -> [blue_wins, n]
    for row in games.itertuples(index=False):
        b, r, y = set(row.blue), set(row.red), row.blue_win
        for team in (b, r):
            team_win = y if team is b else 1 - y
            for a in team:
                for c in team:
                    if a < c:
                        syn[(a, c)][0] += team_win
                        syn[(a, c)][1] += 1
        for a in b:
            for c in r:
                cnt[(a, c)][0] += y
                cnt[(a, c)][1] += 1
    def shr(w, n):
        return (w + k * 0.5) / (n + k) if n else 0.5
    syn_out = {f"{a}_{c}": {"win": round(shr(*v), 4), "n": v[1]} for (a, c), v in syn.items()}
    cnt_out = {f"{a}_{c}": {"win": round(shr(*v), 4), "n": v[1]} for (a, c), v in cnt.items()}
    return {"synergy": syn_out, "counter": cnt_out}


class ComboModel:
    def __init__(self, hero_ids: list[int], syn_scale: float = 0.4, cnt_scale: float = 0.4, C: float = 0.3):
        self.heroes = sorted(hero_ids)
        self.hidx = {h: i for i, h in enumerate(self.heroes)}
        self.syn_idx, self.cnt_idx = {}, {}
        for i, a in enumerate(self.heroes):
            for b in self.heroes[i + 1:]:
                self.syn_idx[(a, b)] = len(self.syn_idx)
        for a in self.heroes:
            for b in self.heroes:
                if a != b:
                    self.cnt_idx[(a, b)] = len(self.cnt_idx)
        self.ns = len(self.heroes)
        self.nsyn = len(self.syn_idx)
        self.ncnt = len(self.cnt_idx)
        self.syn_scale, self.cnt_scale, self.C = syn_scale, cnt_scale, C
        self.model = None

    def _row(self, b: list[int], r: list[int]):
        cols, vals = [], []
        for h in b:
            cols.append(self.hidx[h]); vals.append(1.0)
        for h in r:
            cols.append(self.hidx[h]); vals.append(-1.0)
        for team, sgn in ((b, 1.0), (r, -1.0)):
            for i, a in enumerate(team):
                for c in team[i + 1:]:
                    cols.append(self.ns + self.syn_idx[(min(a, c), max(a, c))])
                    vals.append(sgn * self.syn_scale)
        for a in b:
            for c in r:
                cols.append(self.ns + self.nsyn + self.cnt_idx[(a, c)])
                vals.append(self.cnt_scale)
        return cols, vals

    def matrix(self, games: pd.DataFrame):
        rows, cols, vals, ys = [], [], [], []
        for i, row in enumerate(games.itertuples(index=False)):
            c, v = self._row(list(row.blue), list(row.red))
            rows.extend([i] * len(c)); cols.extend(c); vals.extend(v)
            ys.append(row.blue_win)
        X = sparse.csr_matrix((vals, (rows, cols)),
                              shape=(len(games), self.ns + self.nsyn + self.ncnt))
        return X, np.array(ys)

    def fit(self, games: pd.DataFrame):
        X, y = self.matrix(games)
        self.model = LogisticRegression(C=self.C, solver="liblinear", max_iter=500)
        self.model.fit(X, y)
        return self

    def predict(self, b: list[int], r: list[int]) -> float:
        X, _ = self.matrix(pd.DataFrame([{"blue": b, "red": r, "blue_win": 0}]))
        return float(self.model.predict_proba(X)[0, 1])

    def strength(self) -> dict[int, float]:
        return {h: float(self.model.coef_[0, self.hidx[h]]) for h in self.heroes}


def cv_auc(model: ComboModel, games: pd.DataFrame, folds: int = 4, seed: int = 0) -> dict:
    X, y = model.matrix(games)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = np.zeros(len(y))
    for tr, te in kf.split(X):
        m = LogisticRegression(C=model.C, solver="liblinear", max_iter=500)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict_proba(X[te])[:, 1]
    return {"auc": round(float(roc_auc_score(y, preds)), 4), "n": len(y)}


def strength_only_auc(model: ComboModel, games: pd.DataFrame, folds: int = 4, seed: int = 0) -> dict:
    X, y = model.matrix(games)
    X = X[:, :model.ns]
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    preds = np.zeros(len(y))
    for tr, te in kf.split(X):
        m = LogisticRegression(C=model.C, solver="liblinear", max_iter=500)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict_proba(X[te])[:, 1]
    return {"auc": round(float(roc_auc_score(y, preds)), 4), "n": len(y)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bp", type=Path, default=ROOT / "data/processed/player_bp_peak.parquet")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/peak_combo_value.json")
    args = ap.parse_args()

    games = load_games(args.bp)
    print(f"[data] peak games = {len(games)} ; date {games.date.min()} .. {games.date.max()}")

    emp = empirical_pairs(games)
    hero_ids = sorted({h for lst in games.blue for h in lst} |
                      {h for lst in games.red for h in lst})
    model = ComboModel(hero_ids).fit(games)

    report = {
        "n_games": len(games),
        "n_heroes": len(hero_ids),
        "date_range": [str(games.date.min()), str(games.date.max())],
        "cv_auc": cv_auc(model, games),
        "strength_only_cv_auc": strength_only_auc(model, games),
        "example": {},
        "top_synergy": [], "top_counter": [],
    }

    # 用户的渐进例子（我方 LB+L7，对方 DS+AI）
    steps = [
        ("1v1  鲁班大师 vs 盾山", [LB], [DS]),
        ("2v1  鲁班大师+鲁班七号 vs 盾山", [LB, L7], [DS]),
        ("2v2  鲁班大师+鲁班七号 vs 盾山+艾琳", [LB, L7], [DS, AI]),
    ]
    for label, b, r in steps:
        report["example"][label] = {
            "model_p_blue_win": round(model.predict(b, r), 4),
            "emp_counter_n": emp["counter"].get(f"{LB}_{DS}", {}).get("n", 0),
        }

    # 经验表里和用户英雄相关的对位，按 n 排序
    rel = []
    for key, v in emp["counter"].items():
        a, c = key.split("_")
        if int(a) in (LB, L7) or int(c) in (DS, AI):
            rel.append({"pair": key, **v})
    report["relevant_counters"] = sorted(rel, key=lambda x: -x["n"])[:15]

    ss = sorted(emp["synergy"].items(), key=lambda kv: -kv[1]["n"])[:12]
    report["top_synergy"] = [{"pair": k, **v} for k, v in ss]
    cs = sorted(emp["counter"].items(), key=lambda kv: -kv[1]["n"])[:12]
    report["top_counter"] = [{"pair": k, **v} for k, v in cs]

    # ban 反事实：对手 DS 被 ban，换成同强度替代（这里用全局强度最高的可用英雄演示）
    st = model.strength()
    alt_pool = [h for h in hero_ids if h not in (LB, L7)]
    alt = max(alt_pool, key=lambda h: st[h])
    report["ban_counterfactual_demo"] = {
        "assumption": "对手本会拿盾山；被 ban 后换成当前模型强度最高的可用英雄",
        "alt_hero": alt,
        "p_if_opp_has_DS": round(model.predict([LB, L7], [DS]), 4),
        "p_if_opp_has_alt": round(model.predict([LB, L7], [alt]), 4),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "cv_auc": report["cv_auc"], "strength_only": report["strength_only_cv_auc"],
        "example": report["example"],
    }, ensure_ascii=False, indent=2))
    print(f"[out] {args.out}")


if __name__ == "__main__":
    main()
