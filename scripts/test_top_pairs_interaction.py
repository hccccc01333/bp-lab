"""只估高频共现的英雄 pair 交互（统计功效足够的版本）。

前面的裸 pair 测试无力：7,200 维摊到 5,613 局，每 pair 约 8 局。
这里先筛选出共现次数 >= --min-count 的 pair（可能上百局），只对它们估交互，
再看 CV R² 是否显著超过纯线性基线（约 0.178）。

若显著超过 → 腾讯分里确有协同结构，逐手 delta 被 attenuation 压低（蒸馏不完整）。
若没有     → 在这些高功效 pair 上也没检出交互，蒸馏偏差的证据就更弱。

用法:
    python scripts/test_top_pairs_interaction.py --min-count 60
"""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
LABELS = ROOT / "data/processed/lineup_winrate.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-count", type=int, default=60)
    args = ap.parse_args()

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

    heroes = sorted({h for b, r in bp.values() for h in list(b) + list(r)})
    hidx = {h: i for i, h in enumerate(heroes)}

    # 共现统计（同队）
    cnt = defaultdict(int)
    for b, rd in bp.values():
        for team in (b, rd):
            for x in range(5):
                for z in range(x + 1, 5):
                    cnt[(team[x], team[z])] += 1
    top = {p: i for i, (p, c) in enumerate(
        sorted(((p, c) for p, c in cnt.items() if c >= args.min_count), key=lambda t: -t[1]))}
    print(f"games={len(bp)} 同队 pair 总数={len(cnt)}  共现>={args.min_count} 的 pair={len(top)}")
    if top:
        show = list(top)[:5]
        print("  最高共现:", [(p, cnt[p]) for p in show])

    Xa, y = [], []
    bi, bj, bv = [], [], []
    for i, r in enumerate(r for r in rows if r["game_key"] in bp):
        b, rd = bp[r["game_key"]]
        row = np.zeros(len(heroes))
        for h in b:
            row[hidx[h]] += 1
        for h in rd:
            row[hidx[h]] -= 1
        Xa.append(row)
        y.append(float(r["lineup_winrate"]))
        for team, sgn in ((b, 1), (rd, -1)):
            for x in range(5):
                for z in range(x + 1, 5):
                    key = (team[x], team[z]) if team[x] < team[z] else (team[z], team[x])
                    if key in top:
                        bi.append(i)
                        bj.append(top[key])
                        bv.append(sgn)

    Xa = np.array(Xa)
    y = np.array(y)
    Xp = sparse.csr_matrix((bv, (bi, bj)), shape=(len(y), max(len(top), 1)))
    print(f"n={len(y)}  pair 特征 nnz={Xp.nnz}（平均每局 {Xp.nnz/len(y):.1f} 个）")

    splits = list(KFold(5, shuffle=True, random_state=0).split(Xa))

    def cv(X, tag):
        best = -9
        for a in (1, 3, 6, 20):
            pred = np.zeros_like(y)
            for tr, te in splits:
                m = Ridge(alpha=a).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            if r2 > best:
                best, ba = r2, a
        print(f"{tag:28s} alpha={ba:<4} CV R^2={best:+.4f}")
        return best

    print()
    r_a = cv(Xa, "additive")
    r_b = cv(sparse.hstack([sparse.csr_matrix(Xa), Xp]).tocsr(), "additive + top-pair")
    print(f"\n[结果] additive={r_a:.4f}  +top-pair={r_b:.4f}  增益={r_b-r_a:+.4f}")


if __name__ == "__main__":
    main()
