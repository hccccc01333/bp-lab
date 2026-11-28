"""Experiment A: is there a credible draft-value ordering before we search?

Pre-registered in docs/value_credibility_protocol.md.  Run that protocol FIRST;
this script only reports the pre-registered metrics and the GO/NO-GO rule.

Two-stage decomposition:
    z = logit(p8) = F(logit of out-of-sample prematch LR) + g(lineup) + eps

`g` is evaluated out-of-fold (GroupKFold by match_id) on the residual.  We
report incremental R^2, a series-clustered bootstrap CI, fold signs, and a
label-shuffle null.  No selector Top-k, no OPE, no win-rate claim.

Usage
-----
    python -I scripts/experiment_value_credibility.py

Outputs
-------
    reports/value_credibility_a.json
    reports/value_credibility_a.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/v12_draft_curves.parquet"
CAPS = ROOT / "data/kb/hero_capabilities_133.csv"
HEROES = ROOT / "data/processed/heroes.parquet"
META = ROOT / "data/processed/91m/meta_prior.npz"
PHASE = ROOT / "data/processed/91m/phase_prior.npz"
OUT_JSON = ROOT / "reports/value_credibility_a.json"
OUT_MD = ROOT / "reports/value_credibility_a.md"

CORE = ["前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动"]
ROLES = ["对抗路", "打野", "中路", "发育路", "游走"]
N_SPLITS = 5
N_BOOT = 5000
N_SHUFFLE = 500
SEED = 20261119

# Pre-registered GO thresholds (docs/value_credibility_protocol.md §4)
MIN_DR2 = 0.02
MIN_PARTIAL_R = 0.15
MIN_FOLD_SIGN = 4


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 0.01, 0.99)
    return np.log(p / (1.0 - p))


def build_struct(df: pd.DataFrame) -> np.ndarray:
    caps_df = pd.read_csv(CAPS)
    cap = {int(r.hero_id): np.array([float(r[c]) for c in CORE]) for _, r in caps_df.iterrows()}
    heroes = pd.read_parquet(HEROES)
    role = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}

    def side(picks) -> np.ndarray:
        c = np.sum([cap.get(int(h), np.zeros(len(CORE))) for h in picks], axis=0) / 5.0
        rc = np.zeros(len(ROLES))
        for h in picks:
            r = role.get(int(h))
            if r in ROLES:
                rc[ROLES.index(r)] += 1.0
        rc /= 5.0
        missing = float((rc == 0).sum()) / 5.0
        distinct = float((rc > 0).sum()) / 5.0
        return np.concatenate([c, rc, [missing, distinct]])

    blue = np.stack([side(p) for p in df["blue_picks"]])
    red = np.stack([side(p) for p in df["red_picks"]])
    return (blue - red).astype(np.float64)


def build_meta(df: pd.DataFrame) -> np.ndarray:
    meta = np.load(META)
    dates = [str(x) for x in meta["dates"]]
    mh = {int(h): i for i, h in enumerate(meta["hero_ids"])}
    prior = np.asarray(meta["prior"], dtype=np.float64)
    phase = np.load(PHASE)
    ph = {int(h): i for i, h in enumerate(phase["hero_ids"])}
    scale = np.asarray(phase["scale_z"], dtype=np.float64)
    mid = np.asarray(phase["mid_curve_z"], dtype=np.float64)

    out = np.zeros((len(df), 3))
    for i, row in enumerate(df.itertuples(index=False)):
        d = str(row.date)[:10]
        idx = int(np.searchsorted(np.array(dates), d, side="right")) - 1
        idx = max(0, min(idx, prior.shape[0] - 1))
        pr = prior[idx]

        def strength(picks, arr, mapping):
            vals = [arr[mapping[int(h)]] for h in picks if int(h) in mapping]
            return float(np.mean(vals)) if vals else 0.0

        out[i, 0] = (strength(row.blue_picks, pr, mh)
                     - strength(row.red_picks, pr, mh))
        out[i, 1] = (strength(row.blue_picks, scale, ph)
                     - strength(row.red_picks, scale, ph))
        out[i, 2] = (strength(row.blue_picks, mid, ph)
                     - strength(row.red_picks, mid, ph))
    return out


def build_hero(df: pd.DataFrame) -> np.ndarray:
    ids = sorted({int(h) for p in df["blue_picks"] for h in p}
                 | {int(h) for p in df["red_picks"] for h in p})
    idx = {h: i for i, h in enumerate(ids)}
    X = np.zeros((len(df), len(ids)))
    for i, row in enumerate(df.itertuples(index=False)):
        for h in row.blue_picks:
            X[i, idx[int(h)]] += 1.0
        for h in row.red_picks:
            X[i, idx[int(h)]] -= 1.0
    return X


def fit_oof(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
            alpha: float, tune: bool = False,
            ) -> tuple[np.ndarray, list[float], float]:
    """GroupKFold OOF ridge predictions, per-fold dR2, and alpha used."""
    pred = np.zeros(len(y), dtype=float)
    fold_dr2: list[float] = []
    gkf = GroupKFold(n_splits=N_SPLITS)
    used_alpha = alpha
    for tr, te in gkf.split(X, y, groups):
        mu, sd = X[tr].mean(axis=0), X[tr].std(axis=0)
        sd[sd < 1e-8] = 1.0
        Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
        a = alpha
        if tune:
            inner = GroupKFold(n_splits=N_SPLITS)
            best = (np.inf, alpha)
            for cand in (1.0, 10.0, 100.0, 1000.0):
                errs = []
                for itr, iva in inner.split(Xtr, y[tr], groups[tr]):
                    m = Ridge(alpha=cand).fit(Xtr[itr], y[tr][itr])
                    errs.append(float(np.mean((y[tr][iva] - m.predict(Xtr[iva])) ** 2)))
                if np.mean(errs) < best[0]:
                    best = (float(np.mean(errs)), cand)
            a = best[1]
            used_alpha = a
        model = Ridge(alpha=a).fit(Xtr, y[tr])
        p = model.predict(Xte)
        pred[te] = p
        base = float(np.sum(y[te] ** 2))
        fold_dr2.append(1.0 - float(np.sum((y[te] - p) ** 2)) / base if base > 0 else 0.0)
    return pred, fold_dr2, used_alpha


def cluster_ci(r: np.ndarray, pred: np.ndarray, groups: np.ndarray,
               n: int = N_BOOT, seed: int = SEED) -> list[float]:
    series = np.unique(groups)
    per = []
    for s in series:
        ix = np.where(groups == s)[0]
        per.append((float(np.sum(r[ix] ** 2)),
                    float(np.sum((r[ix] - pred[ix]) ** 2))))
    base = np.array([p[0] for p in per])
    new = np.array([p[1] for p in per])
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(series), size=(n, len(series)))
    b, ns = base[pick].sum(axis=1), new[pick].sum(axis=1)
    d = 1.0 - ns / np.maximum(b, 1e-12)
    return [float(x) for x in np.quantile(d, [0.025, 0.5, 0.975])]


def shuffle_null(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
                 alpha: float, n: int = N_SHUFFLE, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        yp = y[rng.permutation(len(y))]
        p, _, _ = fit_oof(X, yp, groups, alpha=alpha, tune=False)
        vals.append(1.0 - float(np.sum((yp - p) ** 2)) / float(np.sum(yp ** 2)))
    return np.array(vals)


def main() -> None:
    df = pd.read_parquet(DATA)
    y_camp1 = df["y_camp1"].to_numpy(dtype=int)
    p8 = df["p8"].to_numpy(dtype=float)
    f = df["f_lr"].to_numpy(dtype=float)
    z = logit(p8)
    F = logit(f)
    groups = df["match_id"].to_numpy()

    # Baseline: z ~ F (with intercept). Residual is what g must explain.
    A = np.column_stack([np.ones(len(z)), F])
    beta = np.linalg.lstsq(A, z, rcond=None)[0]
    r = z - A @ beta
    base_r2 = 1.0 - float(np.sum(r ** 2)) / float(np.sum((z - z.mean()) ** 2))

    features = {
        "g_hero": (build_hero(df), None, True),
        "g_struct": (build_struct(df), 10.0, False),
        "g_meta": (build_meta(df), 10.0, False),
    }

    report = {
        "protocol": "docs/value_credibility_protocol.md",
        "data": str(DATA),
        "n_games": int(len(df)), "n_series": int(df["match_id"].nunique()),
        "date_min": str(df["date"].min()), "date_max": str(df["date"].max()),
        "instrument_checks": {
            "auc_f_lr_on_y_camp1": float(roc_auc_score(y_camp1, f)),
            "auc_p8_on_y_camp1": float(roc_auc_score(y_camp1, p8)),
            "corr_F_z": float(np.corrcoef(F, z)[0, 1]),
            "base_R2_F_on_z": base_r2,
        },
        "thresholds": {"dR2": MIN_DR2, "partial_r": MIN_PARTIAL_R,
                       "fold_sign": MIN_FOLD_SIGN},
        "results": {},
    }

    print("[checks]", json.dumps(report["instrument_checks"], ensure_ascii=False), flush=True)

    for name, (X, alpha, tune) in features.items():
        pred, folds, used_alpha = fit_oof(X, r, groups, alpha=alpha or 10.0, tune=tune)
        dr2 = 1.0 - float(np.sum((r - pred) ** 2)) / float(np.sum(r ** 2))
        pr = float(np.corrcoef(pred, r)[0, 1]) if pred.std() > 1e-12 else 0.0
        ci = cluster_ci(r, pred, groups)
        null = shuffle_null(X, r, groups, alpha=used_alpha)
        p95 = float(np.quantile(null, 0.95))
        passes = {
            "dR2>0.02": bool(dr2 > MIN_DR2),
            "partial_r>0.15": bool(pr > MIN_PARTIAL_R),
            "cluster_ci_lower>0": bool(ci[0] > 0),
            "shuffle_p95<dR2": bool(p95 < dr2),
            "fold_sign>=4": bool(sum(d > 0 for d in folds) >= MIN_FOLD_SIGN),
        }
        report["results"][name] = {
            "dim": int(X.shape[1]), "alpha": float(used_alpha),
            "dR2": float(dr2), "partial_r": pr,
            "cluster_ci95": ci, "fold_dR2": [float(x) for x in folds],
            "fold_sign": int(sum(d > 0 for d in folds)),
            "shuffle_p95": p95, "shuffle_mean": float(null.mean()),
            "passes": passes, "PASS": all(passes.values()),
        }
        print(f"[{name:9s}] dim={X.shape[1]:3d} alpha={used_alpha:7.1f} "
              f"dR2={dr2:+.4f} pr={pr:+.3f} CI=[{ci[0]:+.4f},{ci[2]:+.4f}] "
              f"sign={sum(d > 0 for d in folds)}/5 shuffle_p95={p95:+.4f} "
              f"PASS={all(passes.values())}", flush=True)

    report["GO"] = any(v["PASS"] for v in report["results"].values())
    report["decision"] = ("GO: 允许启动实验 B（仅代理目标收益）" if report["GO"]
                          else "NO-GO: 不启动 B/C，转样本积累 + 教练盲评")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 实验 A 结果：Draft Value 可信度检验",
        "",
        f"> 自动判定：**{report['decision']}**",
        "",
        f"固定验证集：{report['n_games']} 局 / {report['n_series']} 个大场，"
        f"{report['date_min']} ~ {report['date_max']}。",
        "集合规格见 [docs/value_credibility_protocol.md](docs/value_credibility_protocol.md)，"
        "构建审计见 `reports/v12_draft_curves.json`。",
        "",
        "## 1. 仪器自检",
        "",
        "| 检查 | 值 | 读法 |",
        "|---|---:|---|",
        f"| AUC(f=样本外赛前LR → 最终胜负, camp 视角) | "
        f"{report['instrument_checks']['auc_f_lr_on_y_camp1']:.4f} | 赛前强度有效 |",
        f"| AUC(p8 → 最终胜负) | {report['instrument_checks']['auc_p8_on_y_camp1']:.4f} | "
        f"V12 早期优势是干净的标签源 |",
        f"| corr(F, z) | {report['instrument_checks']['corr_F_z']:+.4f} | 方向应为正 |",
        f"| 基线 R²(F → z) | {report['instrument_checks']['base_R2_F_on_z']:.4f} | "
        f"g 需要解释的是剩余部分 |",
        "",
        "## 2. 预注册指标（OOF，按大场分组）",
        "",
        "| g | dim | ΔR² | partial r | cluster 95% CI | fold sign | shuffle p95 | 判定 |",
        "|---|--:|--:|--:|---|---|--:|---|",
    ]
    for name, v in report["results"].items():
        ci = v["cluster_ci95"]
        lines.append(
            f"| {name} | {v['dim']} | {v['dR2']:+.4f} | {v['partial_r']:+.3f} | "
            f"[{ci[0]:+.4f}, {ci[2]:+.4f}] | {v['fold_sign']}/5 | "
            f"{v['shuffle_p95']:+.4f} | {'PASS' if v['PASS'] else 'FAIL'} |"
        )
    lines += [
        "",
        "通过门槛（全部同时满足）：ΔR² > 0.02、partial r > 0.15、"
        "cluster bootstrap 95% CI 下界 > 0、shuffle p95 < 实际 ΔR²、fold sign ≥ 4/5。",
        "",
        "## 3. 结论口径",
        "",
    ]
    if report["GO"]:
        lines += [
            "至少一个预设的 `g` 通过了全部门槛，允许启动实验 B（有限深度搜索）。"
            "注意：`p8` 是 V12 的早期优势代理量，不是真实胜负；搜索结果只能称"
            "**代理目标收益**，不能宣称真实比赛胜率提升。",
        ]
    else:
        lines += [
            "**没有任何预设的 `g` 通过全部门槛 → 不启动实验 B / C，不扩大搜索算力。**",
            "",
            "这与 [docs/eval_ope_conclusion.md](eval_ope_conclusion.md) 的结论同源："
            "在缺少可信 outcome / value 模型时，搜索只会更高效地优化错误目标。",
            "按协议只记为“当前固定集上**未观察到**可用的代理价值排序”，**不是证明阵容无用**。"
            "后续两条路线：",
            "",
            "1. 扩大有 minute 快照的样本（每日 live capture，目标 500–1000 局），"
            "再重跑本协议；",
            "2. 用 [docs/coach_blind_eval.md](coach_blind_eval.md) 的盲评工具做独立人类评估。",
        ]
    lines += [
        "",
        "## 4. 限制",
        "",
        "- 固定集只有约 200 局 / 60 个大场，cluster CI 与 shuffle 对照是必需的防噪声控制；",
        "- `g_hero` 用完整 10 人阵容，是赛后终态，不是 BP 前缀；通过也只说明排序尺子可用，"
        "不说明搜索一定超过教练；",
        "- `g_meta` 使用 91m 快照，仅作对照，不视为可部署特征；",
        "- 本协议不评估 Top-k，也不评估 OPE（后者已证明不可行）。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[out] {OUT_JSON}")
    print(f"[out] {OUT_MD}")
    print(f"[decision] {report['decision']}")


if __name__ == "__main__":
    main()
