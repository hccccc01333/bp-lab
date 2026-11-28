"""检验：阵容分是否被"两两交互"主导（即线性蒸馏是否因省略交互而衰减）。

若加入同队两两交互后 CV R² 明显高于纯线性（约 0.167），说明：
- 腾讯的分确有强交互结构；
- 此前用全局线性系数算出的逐手 delta 被 attenuation 压低，
  +0.108 分是下界而非真值。

用法:
    python scripts/test_pair_interactions.py
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
LABELS = ROOT / "data/processed/lineup_winrate.jsonl"


def load():
    rows = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("lineup_winrate") is not None:
            rows.append(r)
    want = {r["game_key"] for r in rows}
    bp = {}
    for f in (PEAK_REPO / "games").glob("*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            k = o.get("game_key")
            if k in want and k not in bp:
                b, r_ = set(), set()
                for x in o.get("bp", []):
                    if x.get("kind") != "pick":
                        continue
                    (b if x.get("team") == "blue" else r_).add(int(x["hero_id"]))
                if len(b) == 5 and len(r_) == 5:
                    bp[k] = (sorted(b), sorted(r_))
    return rows, bp


def main() -> None:
    rows, bp = load()
    heroes = sorted({h for b, r in bp.values() for h in list(b) + list(r)})
    hidx = {h: i for i, h in enumerate(heroes)}

    pairs: dict[tuple[int, int], int] = {}

    def pid(a: int, b: int) -> int:
        k = (a, b) if a < b else (b, a)
        if k not in pairs:
            pairs[k] = len(pairs)
        return pairs[k]

    base_rows, y = [], []
    bi, bj, bv = [], [], []
    i = 0
    for r in rows:
        k = r["game_key"]
        if k not in bp:
            continue
        b, rd = bp[k]
        row = np.zeros(len(heroes))
        for h in b:
            row[hidx[h]] += 1
        for h in rd:
            row[hidx[h]] -= 1
        base_rows.append(row)
        y.append(float(r["lineup_winrate"]))
        for team, sgn in ((b, 1), (rd, -1)):
            for x in range(5):
                for z in range(x + 1, 5):
                    bi.append(i)
                    bj.append(pid(team[x], team[z]))
                    bv.append(sgn)
        i += 1

    Xb = np.array(base_rows)
    y = np.array(y)
    Xp = sparse.csr_matrix((bv, (bi, bj)), shape=(i, len(pairs)))
    print(f"n={i}  base_p={Xb.shape[1]}  pair_p={len(pairs)}  nnz={Xp.nnz}")

    kf = KFold(5, shuffle=True, random_state=0)
    splits = list(kf.split(Xb))

    def cv_r2(X, alpha: float, tag: str) -> float:
        pred = np.zeros_like(y)
        for tr, te in splits:
            m = Ridge(alpha=alpha, solver="lsqr", max_iter=5000)
            m.fit(X[tr], y[tr])
            pred[te] = m.predict(X[te])
        r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        print(f"{tag:24s} alpha={alpha:<7} CV R^2={r2:+.4f}  MAE={np.abs(y-pred).mean():.3f}")
        return r2

    print("\n--- additive（仅英雄线性）")
    base = [cv_r2(Xb, a, "additive") for a in (2, 6, 20)]

    Xs = sparse.hstack([sparse.csr_matrix(Xb), Xp]).tocsr()
    print("\n--- additive + 同队两两交互")
    pair = [cv_r2(Xs, a, "additive+pair") for a in (20, 60, 200, 600)]

    print(f"\n[结论] additive best={max(base):.4f}  +pair best={max(pair):.4f}  "
          f"增益={max(pair)-max(base):+.4f}")


if __name__ == "__main__":
    main()
