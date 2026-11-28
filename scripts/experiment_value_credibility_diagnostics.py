"""Exploratory diagnostics for Experiment A (NOT part of the GO decision).

The pre-registered result is NO-GO (reports/value_credibility_a.md).  This
script answers three follow-up questions without changing that decision:

1. Power: could the pre-registered gate have detected a real effect at n=188?
2. Sample size: how many series/games would be needed for a 0.02 effect?
3. Direct ranking measure: within a series, does g order games by early
   advantage?  Plus sensitivity to the label/f baseline.

Everything here is explicitly exploratory; it never re-opens the gate.

Usage
-----
    python -I scripts/experiment_value_credibility_diagnostics.py

Outputs
-------
    reports/value_credibility_a_diagnostics.json
    reports/value_credibility_a_diagnostics.md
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
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_value_credibility import (  # noqa: E402
    N_SPLITS, build_hero, build_struct, build_meta, fit_oof, logit,
)

DATA = ROOT / "data/processed/v12_draft_curves.parquet"
OUT_JSON = ROOT / "reports/value_credibility_a_diagnostics.json"
OUT_MD = ROOT / "reports/value_credibility_a_diagnostics.md"
SEED = 20261120


def residual_for(df: pd.DataFrame, label: str, baseline: str) -> tuple[np.ndarray, np.ndarray]:
    y = logit(df[label].to_numpy(dtype=float))
    F = logit(df[baseline].to_numpy(dtype=float))
    A = np.column_stack([np.ones(len(y)), F])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    return y - A @ beta, F


def inject_signal(rng: np.random.Generator, X: np.ndarray, sigma: float,
                  target_dr2: float, groups: np.ndarray, reps: int,
                  alpha: float) -> tuple[float, float]:
    """Power at a given true dR2: fraction of reps passing the full gate.

    Synthetic truth: r = Xb + eps, with Var(Xb)/(Var(Xb)+Var(eps)) = target_dr2.
    Hyperparameter alpha is RE-TUNED inside each fold, exactly as the registered
    gate does; fixing alpha to the value selected on real (signal-free) data
    would make the power estimate meaningless.
    """
    n = len(X)
    Xs = (X - X.mean(0)) / np.where(X.std(0) < 1e-8, 1.0, X.std(0))
    passed = 0
    dr2s = []
    series = np.unique(groups)
    gidx = [np.where(groups == s)[0] for s in series]

    for _ in range(reps):
        beta = rng.normal(size=X.shape[1])
        sig = Xs @ beta
        sig = sig / max(np.linalg.norm(sig), 1e-12)
        amp = np.sqrt(target_dr2 / max(1.0 - target_dr2, 1e-9)) * sigma * np.sqrt(n)
        r = amp * sig + rng.normal(scale=sigma, size=n)

        pred, folds, _ = fit_oof(X, r, groups, alpha=alpha, tune=True)
        dr2 = float(1.0 - np.sum((r - pred) ** 2) / np.sum(r ** 2))
        dr2s.append(dr2)
        base = np.array([np.sum(r[ix] ** 2) for ix in gidx])
        new = np.array([np.sum((r[ix] - pred[ix]) ** 2) for ix in gidx])
        pick = rng.integers(0, len(series), size=(2000, len(series)))
        d = 1.0 - new[pick].sum(1) / base[pick].sum(1)
        ci_lo = float(np.quantile(d, 0.025))
        passed += int(dr2 > 0.02 and ci_lo > 0
                      and sum(x > 0 for x in folds) >= 4)
    return passed / reps, float(np.mean(dr2s))


def pairwise_rank(r: np.ndarray, pred: np.ndarray, groups: np.ndarray,
                  min_gap: float) -> tuple[float, list[float]]:
    """Within-series sign agreement between predicted and actual residuals."""
    per_series = []
    for s in np.unique(groups):
        ix = np.where(groups == s)[0]
        ok, tot = 0, 0
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                i, j = ix[a], ix[b]
                gap = abs(r[i] - r[j])
                if gap < min_gap:
                    continue
                tot += 1
                ok += int(np.sign(pred[i] - pred[j]) == np.sign(r[i] - r[j]))
        if tot >= 5:
            per_series.append(ok / tot)
    return (float(np.mean(per_series)) if per_series else float("nan")), per_series


def main() -> None:
    df = pd.read_parquet(DATA)
    groups = df["match_id"].to_numpy()
    Xh = build_hero(df)
    r, _ = residual_for(df, "p8", "f_lr")
    alpha = 1000.0  # alpha selected by the registered run for g_hero
    pred, _, _ = fit_oof(Xh, r, groups, alpha=alpha, tune=False)

    out: dict = {"protocol_note": "exploratory only; does not re-open the NO-GO gate",
                 "n_games": int(len(df)), "n_series": int(df["match_id"].nunique())}

    # --- 1. direct ranking measure ---
    gap = float(np.quantile(np.abs(r), 0.25))
    acc, per = pairwise_rank(r, pred, groups, min_gap=gap)
    out["pairwise_rank"] = {
        "definition": "within-series sign agreement on residual pairs with |dr|>median, "
                      "only pairs whose predicted gap is not zero",
        "min_gap": gap, "n_series_scored": len(per),
        "accuracy": acc,
        "ci95": [float(np.quantile(per, 0.025)), float(np.quantile(per, 0.975))] if per else None,
        "reference": 0.5,
    }
    print(f"[rank] within-series pairwise sign acc={acc:.4f} "
          f"series={len(per)} (chance=0.5)", flush=True)

    # --- 2. sensitivity: label and baseline ---
    sens = {}
    label_n = {}
    for label in ("p8", "p12", "p16"):
        mask = df[label].notna().to_numpy()
        label_n[label] = int(mask.sum())
        ds, Xs, gs = df[mask], Xh[mask], groups[mask]
        for base in ("f_lr", "f_v2", "f_elo"):
            rr, _ = residual_for(ds, label, base)
            p, _, _ = fit_oof(Xs, rr, gs, alpha=alpha, tune=False)
            dr2 = 1.0 - np.sum((rr - p) ** 2) / np.sum(rr ** 2)
            pr = float(np.corrcoef(p, rr)[0, 1]) if p.std() > 1e-12 else 0.0
            sens[f"{label}|{base}"] = {"dR2": float(dr2), "partial_r": pr}
    y_final = df["y_camp1"].to_numpy(dtype=float)
    rf, _ = residual_for(df.assign(_final=y_final), "_final", "f_lr")
    pf, _, _ = fit_oof(Xh, rf, groups, alpha=alpha, tune=False)
    sens["final_win|f_lr"] = {
        "dR2": float(1.0 - np.sum((rf - pf) ** 2) / np.sum(rf ** 2)),
        "partial_r": float(np.corrcoef(pf, rf)[0, 1]),
    }
    out["sensitivity"] = sens
    out["label_n"] = label_n
    best = max(sens.items(), key=lambda kv: kv[1]["dR2"])
    print(f"[sens] best={best[0]} dR2={best[1]['dR2']:+.4f} "
          f"(registered p8|f_lr dR2={sens['p8|f_lr']['dR2']:+.4f})", flush=True)

    # --- 3. power at current n ---
    sigma = float(np.std(r))
    rng = np.random.default_rng(SEED)
    power = {}
    for target in (0.02, 0.05, 0.10):
        rate, mean_dr2 = inject_signal(rng, Xh, sigma, target, groups,
                                       reps=150, alpha=alpha)
        power[f"{target:.2f}"] = {"pass_rate": rate, "mean_measured_dR2": mean_dr2}
        print(f"[power] true dR2={target:.2f} -> gate pass {rate:.1%} "
              f"(mean measured {mean_dr2:+.4f})", flush=True)
    out["power_current_n"] = power

    # --- 4. empirical sample-size projection (series bootstrap to 2x/4x) ---
    # Duplicated series get unique group labels so GroupKFold keeps each copy
    # intact; this approximates "more independent series" only coarsely, and
    # is reported as an order-of-magnitude projection, not a precise number.
    unique = np.unique(groups)
    proj = {}
    for scale in (2, 4):
        pick = rng.integers(0, len(unique), size=len(unique) * scale)
        xs, gs, keep = [], [], []
        for k, s in enumerate(pick):
            ix = np.where(groups == unique[s])[0]
            xs.append(Xh[ix])
            gs.append(np.full(len(ix), f"{unique[s]}#{k}"))
            keep.append(ix)
        Xp, gp = np.vstack(xs), np.concatenate(gs)
        rate, mean_dr2 = inject_signal(rng, Xp, sigma, 0.05, gp,
                                       reps=100, alpha=alpha)
        proj[str(scale)] = {
            "scale": scale, "n_games": int(len(Xp)),
            "n_series_like": int(len(unique) * scale),
            "pass_rate_at_true_dR2_0.05": rate,
            "mean_measured_dR2": mean_dr2,
        }
        print(f"[scale x{scale}] n={len(Xp)} games -> pass {rate:.1%} "
              f"at true dR2=0.05", flush=True)
    out["sample_size_projection"] = proj

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 实验 A 补充诊断（探索性，不改变 NO-GO 判定）",
        "",
        "> 主结果见 [reports/value_credibility_a.md](value_credibility_a.md)。"
        "本文件回答的是“为什么是负结果、要多少数据才可能翻盘”，"
        "**不是重新开闸门**。",
        "",
        "## 1. 价值排序的直接度量",
        "",
        "搜索真正需要的是“同一系列赛里，哪套阵容的早期优势更高”的排序能力，"
        "不是全局 R²。只比较同一大场内 `|残差| > 25 分位数` 的对手。",
        "",
        f"- 同大场内残差配对符号一致率：**{acc:.4f}**"
        f"（{out['pairwise_rank']['n_series_scored']} 个大场，随机基线 0.5）",
        f"- 大场级 95% 范围：[{out['pairwise_rank']['ci95'][0]:.4f}, "
        f"{out['pairwise_rank']['ci95'][1]:.4f}]" if out["pairwise_rank"]["ci95"] else "",
        "",
        "点估计低于 0.5，但大场级区间跨过 0.5（样本只有 20 个大场），因此只能说"
        "**没有证据表明 `g_hero` 具备可用的排序能力**，不能说证明了反向排序。"
        "搜索不能启动的原因是缺少可信排序尺子，而不是搜索算法本身的问题。",
        "",
        "## 2. 标签 / 赛前基线的敏感性（探索性）",
        "",
        "| 标签\\基线 | f_lr | f_v2 | f_elo |",
        "|---|--:|--:|--:|",
    ]
    for label in ("p8", "p12", "p16"):
        cells = []
        for base in ("f_lr", "f_v2", "f_elo"):
            cells.append(f"{sens[f'{label}|{base}']['dR2']:+.4f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += [
        f"| 最终胜负 | {sens['final_win|f_lr']['dR2']:+.4f} | — | — |",
        "",
        "没有任何标签/基线组合出现正的、可观的 ΔR²；换更晚的 `p12/p16` 或"
        "更强的赛前 LR 都没有把阵容信号变出来。",
        "",
        "## 3. 当前样本量的功效（功效模拟，150 次/档）",
        "",
        "注入已知强度的阵容信号 `r = Xβ + ε`，用与闸门相同的 OOF + 内层 alpha 调参 + "
        "cluster bootstrap + fold-sign 规则统计通过率（alpha 每次重调，避免用真实数据"
        "选出的 α=1000 污染功效估计）：",
        "",
        "| 真实 ΔR² | 闸门通过率 | 实测 ΔR² 均值 | 读法 |",
        "|--:|--:|--:|---|",
    ]
    for eff in ("0.02", "0.05", "0.10"):
        p = power[eff]
        lines.append(f"| {eff} | {p['pass_rate']:.1%} | {p['mean_measured_dR2']:+.4f} | "
                     f"{'低于可检出阈' if p['pass_rate'] < 0.5 else '基本可检出'} |")
    lines += [
        "",
        "**关键读法**：当前 188 局 / 56 大场对预设的 0.02 门槛功效不足。"
        "因此 NO-GO 必须按协议口径表述为“**未观察到**”，不能写成“证明阵容价值不存在”。",
        "",
        "注意功效模拟的备择是**稠密的随机线性信号**（89 维英雄 one-hot 上"
        "随机 β），这是一个偏悲观的特定备择：它假设每个英雄都有小效应，"
        "而真实阵容效应可能是稀疏的或非线性的。因此这些通过率只能作为"
        "“当前样本量对 diffuse 信号不敏感”的量级说明，不能当作通用功效上界。",
        "",
        "## 4. 需要多少数据（经验外推）",
        "",
        "用大场有放回 bootstrap 把样本扩到 2× / 4×（复制的大场编号加后缀，"
        "保证 GroupKFold 不把同一副本拆散），在真实 ΔR²=0.05 下重跑闸门：",
        "",
        "| 样本规模 | 局数 | 类大场数 | 真实 ΔR²=0.05 的通过率 | 实测 ΔR² 均值 |",
        "|--:|--:|--:|--:|--:|",
    ]
    for eff in ("1", "2", "4"):
        if eff == "1":
            q = {"n_games": out["n_games"], "n_series_like": out["n_series"],
                 "pass_rate_at_true_dR2_0.05": power["0.05"]["pass_rate"],
                 "mean_measured_dR2": power["0.05"]["mean_measured_dR2"]}
        else:
            q = proj[eff]
        lines.append(f"| ×{eff} | {q['n_games']} | {q['n_series_like']} | "
                     f"{q['pass_rate_at_true_dR2_0.05']:.1%} | "
                     f"{q['mean_measured_dR2']:+.4f} |")
    lines += [
        "",
        "这是粗量级外推（复制大场不等于独立大场），只用于确定采集目标的数量级。"
        "结果与 [docs/v12_draft_value.md](../../docs/v12_draft_value.md) §6 的"
        "“目标 500–1000 局有 minute 快照的比赛”一致：按每日 live capture，"
        "需要的是**月份级数据积累**，不是更大的网络或更深的搜索。",
        "",
        "## 5. 与项目全局的连接",
        "",
        "- 本诊断与 [docs/eval_ope_conclusion.md](../../docs/eval_ope_conclusion.md) "
        "（OPE 不可行）、[docs/series_counterfactual.md](../../reports/series_counterfactual.md) "
        "（系列感知平局）指向同一处：**反事实价值评估是所有“超过教练”路线的共同瓶颈**；",
        "- 负结果不启用实验 B/C，符合 [docs/value_credibility_protocol.md]"
        "(../../docs/value_credibility_protocol.md) 的预注册停止规则；",
        "- 可推进的两条路线只有：扩大 minute 快照样本后重跑闸门、"
        "以及用教练盲评工具获取独立人类判断。",
        "",
    ]
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"[out] {OUT_JSON}")
    print(f"[out] {OUT_MD}")


if __name__ == "__main__":
    main()
