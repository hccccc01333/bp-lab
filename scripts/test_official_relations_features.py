"""用营地官方关系表构造少量交互特征，检验"阵容分是否含协同/克制结构"。

为什么这样做：裸两两交互（7,200 维）在 5,613 局上摊薄到每 pair 约 8 局，估不出来。
改用营地官方 duo（win_gain）/ counter（index）/ trio（index）作为**有先验的聚合特征**，
参数只有几个，统计功效高得多。

判据：若 interaction 特征的 CV R² 显著高于纯英雄线性（约 0.178），
说明腾讯的分里含协同/克制结构，而我们逐手 delta 用的全局线性系数被 attenuation 压低。

用法:
    python scripts/test_official_relations_features.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
LABELS = ROOT / "data/processed/lineup_winrate.jsonl"
REL = ROOT / "data/processed/camp_hero_relations_ui.jsonl"


def load_games():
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


def load_relations():
    name2id = {}
    duo = {}
    counter = {}
    trio = {}
    for line in REL.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        o = json.loads(line)
        hid = o.get("hero_id")
        if hid is None:
            continue
        nm = o.get("hero_name")
        if nm:
            name2id[str(nm)] = int(hid)
        for d in o.get("duo") or []:
            a, b = d.get("a"), d.get("b")
            if a and b:
                duo[frozenset((str(a), str(b)))] = max(
                    duo.get(frozenset((str(a), str(b))), -9),
                    float(d.get("win_gain") or 0.0),
                )
        for c in o.get("counters") or []:
            other = c.get("hero")
            if other:
                counter[(str(nm), str(other))] = float(c.get("index") or 0.0)
        for t in o.get("trio") or []:
            hs = t.get("heroes")
            if hs and len(hs) == 3:
                trio[frozenset(str(x) for x in hs)] = float(t.get("index") or 0.0)
    return name2id, duo, counter, trio


def main() -> None:
    rows, bp = load_games()
    name2id, duo, counter, trio = load_relations()
    id2name = {v: k for k, v in name2id.items()}
    heroes = sorted({h for b, r in bp.values() for h in list(b) + list(r)})
    hidx = {h: i for i, h in enumerate(heroes)}
    print(f"games={len(bp)} heroes={len(heroes)} duo={len(duo)} counter={len(counter)} trio={len(trio)}")

    Xa, Xi, y = [], [], []
    cov = defaultdict(int)
    for r in rows:
        k = r["game_key"]
        if k not in bp:
            continue
        b, rd = bp[k]
        base = np.zeros(len(heroes))
        for h in b:
            base[hidx[h]] += 1
        for h in rd:
            base[hidx[h]] -= 1

        # duo: 同队两两（官方 win_gain 之和）
        d_blue = d_red = 0.0
        c_blue = c_red = 0
        for team, sgn, acc in ((b, 1, "b"), (rd, -1, "r")):
            for x in range(5):
                for z in range(x + 1, 5):
                    nm1, nm2 = id2name.get(team[x]), id2name.get(team[z])
                    if nm1 and nm2:
                        v = duo.get(frozenset((nm1, nm2)))
                        if v is not None:
                            if sgn > 0:
                                d_blue += v
                                c_blue += 1
                            else:
                                d_red += v
                                c_red += 1

        # counter: 跨队
        net = 0.0
        cnt = 0
        for x in b:
            for z in rd:
                n1, n2 = id2name.get(x), id2name.get(z)
                if not (n1 and n2):
                    continue
                if (n1, n2) in counter:
                    net += counter[(n1, n2)]
                    cnt += 1
                if (n2, n1) in counter:
                    net -= counter[(n2, n1)]
                    cnt += 1

        # trio
        t_blue = t_red = 0.0
        for team, sgn in ((b, 1), (rd, -1)):
            names = [id2name.get(h) for h in team]
            if any(n is None for n in names):
                continue
            for x in range(5):
                for z in range(x + 1, 5):
                    for w in range(z + 1, 5):
                        v = trio.get(frozenset((names[x], names[z], names[w])))
                        if v is not None:
                            if sgn > 0:
                                t_blue += v
                            else:
                                t_red += v

        Xa.append(base)
        Xi.append([d_blue - d_red, c_blue - c_red, net, cnt, t_blue - t_red])
        y.append(float(r["lineup_winrate"]))
        cov["duo_known"] += c_blue + c_red
        cov["counter_known"] += cnt

    Xa, Xi, y = np.array(Xa), np.array(Xi), np.array(y)
    print(f"n={len(y)}  duo 平均每局命中 {cov['duo_known']/len(y):.1f}/20 组合, "
          f"counter 命中 {cov['counter_known']/len(y):.1f}/25 对位")
    print("interaction 特征方差:", np.round(Xi.std(axis=0), 2).tolist())

    kf = KFold(5, shuffle=True, random_state=0)
    splits = list(kf.split(Xa))

    def cv(X, tag):
        best = -9
        for a in (1, 3, 6, 20):
            pred = np.zeros_like(y)
            for tr, te in splits:
                m = Ridge(alpha=a).fit(X[tr], y[tr])
                pred[te] = m.predict(X[te])
            r2 = 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            if r2 > best:
                best, ba, bmae = r2, a, np.abs(y - pred).mean()
        print(f"{tag:26s} best alpha={ba:<4} CV R^2={best:+.4f}  MAE={bmae:.3f}")
        return best

    print()
    r_add = cv(Xa, "additive")
    r_int = cv(Xi, "interactions only")
    r_both = cv(np.hstack([Xa, Xi]), "additive + interactions")
    print(f"\n[结果] additive={r_add:.4f}  interactions={r_int:.4f}  both={r_both:.4f}  "
          f"增益={r_both-r_add:+.4f}")


if __name__ == "__main__":
    main()
