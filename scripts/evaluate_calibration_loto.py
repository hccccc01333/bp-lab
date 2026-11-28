"""Step-0 ruler: distributional calibration of the frozen selector on LOTO.

Top-k answers "did the coach's action rank high?".  It cannot tell a confident,
correct policy from a flat one that got lucky.  For the intent-ambiguity line we
need distributional metrics that measure *probability assignment*:

  * NLL    -log P(expert action | state), over the legal candidate set
  * Brier  sum_c (P(c) - 1[c=expert])^2   (proper, sensitive to full shape)
  * ECE    top-class confidence calibration (|conf - acc| by bin)
  * entropy  mean Shannon entropy of P over candidates (ambiguity proxy)

Everything is computed from the FROZEN v12 logits already cached in
runs/selector_loto_cache.pt -- no retraining, no new yardstick.  The candidate
set and expert label come from runs/selector_loto_rows.pt; decisions whose
expert is outside the wide candidate pool (label == -1) are excluded, exactly as
the existing selector calibration script does.  The extra league 20240004
(outside the 8 LOTO tournaments) is excluded.

Temperature is fitted ONLY on a validation tournament (LOTO leave-one-out
neighbour), reported once on the held-out test tournament.  Uncertainty is a
tournament-cluster paired bootstrap over the 8 folds (never per-decision),
matching the project's LOTO rule.  Bonferroni alpha 0.05/4 (98.75% CI) is used
for the T-fit vs T=1 comparison, consistent with the other gates.

This script writes results but does NOT decide anything: it fixes the measuring
instrument that the L2 soft-label protocol (docs/agent_l2_soft_labels.md) will
use.  Verdicts belong in that pre-registered protocol, written before results.

Usage
-----
    python -I scripts/evaluate_calibration_loto.py
    python -I scripts/evaluate_calibration_loto.py --bonferroni-m 4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))

from experiment_loto_selector import TOURNAMENTS  # noqa: E402

CACHE = ROOT / "runs/selector_loto_cache.pt"
ROWS = ROOT / "runs/selector_loto_rows.pt"
OUT_JSON = ROOT / "reports/calibration_loto.json"
OUT_MD = ROOT / "reports/calibration_loto.md"

PHASES = {"ban": ("ban",), "pick": ("pick",)}
PH_BY_ID = {0: "ban", 1: "pick", 2: "ban", 3: "pick"}


def subset_probs(logits: torch.Tensor, cand: list[int], T: float) -> np.ndarray:
    """Softmax of logits restricted to the legal candidate set, at temperature T."""
    z = logits[cand].double().numpy() / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def metrics_matrix(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Vectorised per-decision metrics from a [n, C] probability matrix.

    labels are positions *within the candidate list* (row `label` field), so a
    single gather against the row index gives the expert probability.
    """
    n = probs.shape[0]
    row = np.arange(n)
    pex = probs[row, labels]
    nll = -np.log(np.clip(pex, 1e-12, 1.0))
    brier = (probs ** 2).sum(1) - 2 * pex + 1.0
    top1 = (probs.argmax(1) == labels).astype(float)
    conf = probs.max(1)
    ent = -(probs * np.log(np.clip(probs, 1e-12, 1.0))).sum(1)
    return {"nll": nll, "brier": brier, "top1": top1, "conf": conf, "ent": ent}


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    out = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            out += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(out)


def fit_temperature(logit_mats: list[np.ndarray], label_vecs: list[np.ndarray],
                    grid=None) -> tuple[float, float]:
    """Find T minimising NLL on validation folds.

    Each fold is a [n, C] matrix of logits restricted to its candidate set and a
    [n] vector of label positions.  All folds are concatenated (candidate sets
    have different sizes, so we stack per fold and concatenate the flattened
    decision rows after softmax).  Temperature scaling is applied in log space:
    softmax(log p / T).
    """
    if grid is None:
        grid = np.linspace(0.5, 4.0, 71)
    flat_logp = []
    flat_lab = []
    for M, lab in zip(logit_mats, label_vecs):
        z = M - M.max(1, keepdims=True)
        p = np.exp(z)
        logp = np.log(np.clip(p / p.sum(1, keepdims=True), 1e-12, 1.0))
        flat_logp.append(logp)
        flat_lab.append(lab)
    LP = np.concatenate(flat_logp, 0)
    LAB = np.concatenate(flat_lab, 0)
    best = (float("inf"), 1.0)
    for T in grid:
        z = LP / T
        z = z - z.max(1, keepdims=True)
        p = np.exp(z)
        p = p / p.sum(1, keepdims=True)
        nll = -np.log(np.clip(p[np.arange(len(LAB)), LAB], 1e-12, 1.0)).mean()
        if nll < best[0]:
            best = (float(nll), float(T))
    return best[1], best[0]


def cluster_boot_paired(a: np.ndarray, b: np.ndarray,
                        cluster_of: np.ndarray, ci: float,
                        n_boot: int = 5000, seed: int = 0) -> dict:
    """Paired bootstrap resampling whole clusters (tournaments).

    a, b are per-cluster aggregate means (one value per fold).  delta = a - b.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.asarray([d[rng.integers(0, len(d), len(d))].mean()
                        for _ in range(n_boot)])
    lo = (1 - ci) / 2
    return {
        "delta": float(d.mean()),
        "ci": [float(np.quantile(boots, lo)), float(np.quantile(boots, 1 - lo))],
        "ci_level": ci, "folds": len(d),
        "sign_a_better": int((d < 0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=CACHE)
    ap.add_argument("--rows", type=Path, default=ROWS)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    ap.add_argument("--out-md", type=Path, default=OUT_MD)
    ap.add_argument("--bonferroni-m", type=int, default=4,
                    help="Family size for CI adjustment (default 4, matches gates).")
    ap.add_argument("--n-boot", type=int, default=5000)
    args = ap.parse_args()

    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    rowsd = torch.load(args.rows, map_location="cpu", weights_only=False)
    logits = cache["logits12"]["all"]
    rows = rowsd["rows"]["wide"]
    league_of = np.asarray(rowsd["league_of"])
    lids = [lid for lid, _ in TOURNAMENTS]
    ci = 1 - 0.05 / args.bonferroni_m

    if logits.shape[0] != len(rows):
        raise SystemExit(f"logits/rows mismatch: {logits.shape[0]} vs {len(rows)}")

    # Pre-index valid decisions by (phase, league): expert must be in candidate
    # pool and league must be one of the 8 LOTO tournaments.
    by_fold: dict[tuple[str, str], list[int]] = {}
    for r in rows:
        ph = PH_BY_ID.get(int(r["ph"]))
        lid = str(league_of[int(r["di"])])
        if ph is None or lid not in lids or int(r["label"]) < 0:
            continue
        by_fold.setdefault((ph, lid), []).append(int(r["di"]))

    report = {
        "protocol": {
            "source": "frozen v12 logits (selector_loto_cache.pt), no retraining",
            "loto_tournaments": lids,
            "filter": "exclude label==-1 (expert outside wide pool) and league 20240004",
            "temperature": "fit on LOTO-neighbour validation tournament, test on held-out tournament",
            "uncertainty": "tournament-cluster paired bootstrap, Bonferroni 98.75% CI",
            "bonferroni_m": args.bonferroni_m, "ci_level": ci,
        },
        "phases": {},
    }

    for ph in ("ban", "pick"):
        fold_rows = {}
        fold_M = {}      # [n, C] logits restricted to candidate set
        fold_lab = {}    # [n] label positions within candidate set
        for j, lid in enumerate(lids):
            idx = by_fold.get((ph, lid), [])
            fold_rows[lid] = idx
            if len(idx) == 0:
                continue
            per_dec = [logits[i][rows[i]["cand"]].double().numpy() for i in idx]
            C = max(len(x) for x in per_dec)
            M = np.full((len(per_dec), C), -1e9, dtype=float)
            for k, x in enumerate(per_dec):
                M[k, :len(x)] = x
            fold_M[lid] = M
            fold_lab[lid] = np.array([int(rows[i]["label"]) for i in idx], dtype=int)

        # For each test fold, validation = adjacent tournament (same convention
        # as B0: previous fold, or next fold for the first one).
        per_fold = {}
        nll1_by_fold, nllT_by_fold, ece1_by_fold, eceT_by_fold = {}, {}, {}, {}
        ent_by_fold, top1_by_fold = {}, {}
        T_by_fold = {}
        for j, lid in enumerate(lids):
            if lid not in fold_M:
                continue
            val_lid = lids[j - 1] if j > 0 else lids[j + 1]
            T, _ = fit_temperature([fold_M[val_lid]], [fold_lab[val_lid]])
            T_by_fold[lid] = T
            M = fold_M[lid]
            lab = fold_lab[lid]
            z1 = M - M.max(1, keepdims=True)
            p1 = np.exp(z1); p1 = p1 / p1.sum(1, keepdims=True)
            m1 = metrics_matrix(p1, lab)
            zT = M / T; zT = zT - zT.max(1, keepdims=True)
            pT = np.exp(zT); pT = pT / pT.sum(1, keepdims=True)
            mT = metrics_matrix(pT, lab)
            e1 = ece(m1["conf"], m1["top1"])
            eT = ece(mT["conf"], mT["top1"])
            nll1_by_fold[lid] = float(m1["nll"].mean())
            nllT_by_fold[lid] = float(mT["nll"].mean())
            ece1_by_fold[lid] = e1
            eceT_by_fold[lid] = eT
            ent_by_fold[lid] = float(m1["ent"].mean())
            top1_by_fold[lid] = float(m1["top1"].mean())
            per_fold[lid] = {
                "n": len(fold_rows[lid]), "T": T,
                "nll_T1": nll1_by_fold[lid], "nll_Tfit": nllT_by_fold[lid],
                "ece_T1": e1, "ece_Tfit": eT,
                "mean_entropy": ent_by_fold[lid], "top1": top1_by_fold[lid],
            }

        active = [lid for lid in lids if lid in per_fold]
        delta_nll = cluster_boot_paired(
            [nllT_by_fold[l] for l in active], [nll1_by_fold[l] for l in active],
            np.array(active), ci, args.n_boot,
        )
        delta_ece = cluster_boot_paired(
            [eceT_by_fold[l] for l in active], [ece1_by_fold[l] for l in active],
            np.array(active), ci, args.n_boot,
        )
        # negative delta = temperature improved (lower NLL/ECE)
        report["phases"][ph] = {
            "folds": per_fold,
            "mean_nll_T1": float(np.mean([nll1_by_fold[l] for l in active])),
            "mean_nll_Tfit": float(np.mean([nllT_by_fold[l] for l in active])),
            "mean_ece_T1": float(np.mean([ece1_by_fold[l] for l in active])),
            "mean_ece_Tfit": float(np.mean([eceT_by_fold[l] for l in active])),
            "mean_entropy": float(np.mean([ent_by_fold[l] for l in active])),
            "mean_top1": float(np.mean([top1_by_fold[l] for l in active])),
            "delta_nll_Tfit_vs_T1": delta_nll,
            "delta_ece_Tfit_vs_T1": delta_ece,
            "n_folds": len(active),
        }
        print(f"[{ph}] folds={len(active)} NLL@T1={report['phases'][ph]['mean_nll_T1']:.4f} "
              f"ECE@T1={report['phases'][ph]['mean_ece_T1']:.4f} "
              f"entropy={report['phases'][ph]['mean_entropy']:.3f} "
              f"dNLL(Tfit-T1)={delta_nll['delta']:+.4f} CI[{delta_nll['ci'][0]:+.4f},{delta_nll['ci'][1]:+.4f}]",
              flush=True)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    lines = [
        "# 第 0 步：选择器分布校准尺子（LOTO）",
        "",
        "> 冻结 v12 logits，无重训。本文件固定**度量工具**，不含任何判定；",
        "> 判定规则写在 L2 软标签预注册协议里（结果前固定）。",
        "",
        f"> 协议：{report['protocol']['filter']}；温度 val/test 分离；"
        f"赛事簇配对 bootstrap，Bonferroni m={args.bonferroni_m} → "
        f"{ci*100:.2f}% CI。",
        "",
        "## 1. 汇总",
        "",
        f"| phase | folds | NLL@T=1 | ECE@T=1 | 熵(歧义代理) | Top-1 | ΔNLL(Tfit−T1) [{ci*100:.2f}% CI] |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ph, v in report["phases"].items():
        d = v["delta_nll_Tfit_vs_T1"]
        lines.append(f"| {ph} | {v['n_folds']} | {v['mean_nll_T1']:.4f} | "
                     f"{v['mean_ece_T1']:.4f} | {v['mean_entropy']:.3f} | "
                     f"{v['mean_top1']:.4f} | {d['delta']:+.4f} "
                     f"[{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}] |")
    lines += ["", "## 2. 逐赛事（ban / pick）", ""]
    for ph, v in report["phases"].items():
        lines += [f"### {ph}", "", "| 赛事 | n | T | NLL@T1 | NLL@Tfit | ECE@T1 | ECE@Tfit | 熵 | Top-1 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for lid, f in v["folds"].items():
            lines.append(f"| {lid} | {f['n']} | {f['T']:.2f} | {f['nll_T1']:.4f} | "
                         f"{f['nll_Tfit']:.4f} | {f['ece_T1']:.4f} | {f['ece_Tfit']:.4f} | "
                         f"{f['mean_entropy']:.3f} | {f['top1']:.4f} |")
        lines.append("")
    lines += [
        "## 3. 用途与边界",
        "",
        "- 这是**尺子**，不是结果：给出当前 one-hot CE 部署选择器的分布校准基线。",
        "- 熵是歧义代理（分布越平 = 该局面越多解），不是教练真实意图的测量。",
        "- 温度只在 val 赛事拟合、在 test 赛事报告；ΔNLL 的 CI 跨 0 表示"
        "温度缩放无稳健收益，不构成对模型的改动授权。",
        "- L2 软标签实验必须复用本脚本的口径（候选集 softmax、label==-1 过滤、"
        "赛事簇 bootstrap、相同 CI），否则两次度量不可比。",
        "",
    ]
    args.out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[out] {args.out_json}  {args.out_md}")


if __name__ == "__main__":
    main()
