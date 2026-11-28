"""KPL 外验：用巅峰赛拟合的阵容分系数，预测 KPL 对局，与腾讯真分对比。

为什么单独做：巅峰赛(2100-2500 排位)与 KPL(职业)是两个分布。若系数不能迁移，
"用腾讯阵容分给 KPL BP 做反事实"就不成立——这是整条线的门槛。

指标说明：
- MAE_raw：直接比（含截距差异，KPL 整体水平可能不同）
- MAE_centered：先各自去均值再比（去掉水平偏移，只看相对结构）
- corr：预测值与真分的相关（排序迁移能力，最关键的指标）

用法:
    python scripts/kpl_external_check.py [--sleep 2.0] [--limit 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

TOOLS = os.environ.get("KPL_CAMP_TOOLS")
if not TOOLS or not Path(TOOLS).is_dir():
    raise SystemExit("set KPL_CAMP_TOOLS to the directory containing camp_client.py")
sys.path.insert(0, TOOLS)
import camp_client  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PEAK_REPO = Path(os.environ.get("KPL_PEAK_REPO", "peak_bp_data_local"))
KPL_REPLAYS = Path(os.environ.get("KPL_REPLAYS_DIR", ""))
LABELS = ROOT / "data/processed/lineup_winrate.jsonl"
OUT = ROOT / "reports/kpl_external_check.json"


# ---------- 巅峰赛：拟合系数 ----------
def load_peak():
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
    X, y = [], []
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
        X.append(row)
        y.append(float(r["lineup_winrate"]))
    return np.array(X), np.array(y), heroes, hidx


# ---------- KPL：读阵容 + 取真分 ----------
def kpl_games():
    for p in sorted(KPL_REPLAYS.iterdir()):
        if not p.is_dir() or not p.name.startswith("camp-"):
            continue
        meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
        norm = json.loads((p / "normalized.json").read_text(encoding="utf-8"))
        blue, red = [], []
        for pl in norm.get("players") or []:
            hid = pl.get("heroId")
            if hid is None:
                continue
            (blue if str(pl.get("camp")) == "1" else red).append(int(hid))
        if len(blue) != 5 or len(red) != 5:
            continue
        yield {"dir": p.name, "meta": meta, "blue": sorted(blue), "red": sorted(red)}


def fetch_score(meta: dict, sleep: float, tries: int = 5) -> float | None:
    body = {"battleType": 16, "gameSeq": str(meta["gameSeq"]),
            "gameSvr": str(meta["gameSvr"]), "relaySvr": str(meta["relaySvr"]),
            "targetRoleId": str(meta.get("playerId") or "")}
    wait = sleep
    for _ in range(tries):
        r = camp_client.call("/game/winningtrend", body)
        b = r.get("body") or {}
        d = b.get("data") or {}
        wr = d.get("winRate")
        if isinstance(wr, list) and wr:
            time.sleep(sleep / 2)
            return float(wr[0])
        if str(r.get("returnCode")) in ("-30107", "-30108"):
            time.sleep(max(wait, 30))
            wait = min(wait * 2, 180)
            continue
        break
    time.sleep(sleep / 2)
    return None


class Ridge:
    """numpy 闭式 ridge（该环境无 sklearn）。X 每行和为 0，故截距即 y 均值。"""

    def __init__(self, alpha: float = 6.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        self.intercept_ = float(y.mean())
        Xc = X - X.mean(axis=0, keepdims=True)
        A = Xc.T @ Xc + self.alpha * np.eye(X.shape[1])
        self.coef_ = np.linalg.solve(A, Xc.T @ (y - self.intercept_))
        return self

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=2.5)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    X, y, heroes, hidx = load_peak()
    model = Ridge(alpha=6.0).fit(X, y)
    pred_peak = model.predict(X)
    r2 = 1 - ((y - pred_peak) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    print(f"[peak] n={len(y)} in-sample R2={r2:.3f} intercept={model.intercept_:.2f}")

    games = list(kpl_games())
    if args.limit:
        games = games[: args.limit]
    print(f"[kpl] games={len(games)}")
    print("[kpl] fetching Tencent scores (sleep=%.1fs, 限流会退避)..." % args.sleep)

    recs = []
    for i, g in enumerate(games, 1):
        score = fetch_score(g["meta"], args.sleep)
        rec = {"dir": g["dir"], "blue": g["blue"], "red": g["red"], "tencent": score}
        if score is not None:
            row = np.zeros(len(heroes))
            for h in g["blue"]:
                if h in hidx:
                    row[hidx[h]] += 1
            for h in g["red"]:
                if h in hidx:
                    row[hidx[h]] -= 1
            rec["pred"] = float(model.predict(row.reshape(1, -1))[0])
        recs.append(rec)
        if i % 10 == 0 or i == len(games):
            got = sum(1 for r in recs if r["tencent"] is not None)
            print(f"  [{i}/{len(games)}] got={got}", flush=True)

    both = [r for r in recs if r.get("tencent") is not None and r.get("pred") is not None]
    result = {"n_kpl_dirs": len(games), "n_scored": len(both)}
    if len(both) >= 5:
        t = np.array([r["tencent"] for r in both])
        p = np.array([r["pred"] for r in both])
        mae_raw = float(np.abs(t - p).mean())
        mae_centered = float(np.abs((t - t.mean()) - (p - p.mean())).mean())
        corr = float(np.corrcoef(t, p)[0, 1])
        result.update({
            "tencent_mean": float(t.mean()), "pred_mean": float(p.mean()),
            "tencent_sd": float(t.std()), "pred_sd": float(p.std()),
            "mae_raw": mae_raw, "mae_centered": mae_centered,
            "corr": corr,
            "peak_baseline_mae": float(np.abs(y - y.mean()).mean()),
        })
        print(f"\n[result] n={len(both)}  tencent mean={t.mean():.2f} sd={t.std():.2f} | "
              f"pred mean={p.mean():.2f} sd={p.std():.2f}")
        print(f"[result] MAE_raw={mae_raw:.2f}  MAE_centered={mae_centered:.2f}  corr={corr:+.3f}")
        print(f"[result] 巅峰赛基线 MAE={result['peak_baseline_mae']:.2f}")
    else:
        print(f"\n[result] 只有 {len(both)} 局拿到真分，不足以评估")
        result["note"] = "insufficient scored KPL games"

    result["samples"] = [{"dir": r["dir"], "tencent": r["tencent"], "pred": r.get("pred")} for r in recs]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[out] {OUT}")


if __name__ == "__main__":
    main()
