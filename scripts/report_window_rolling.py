"""Apply the P0-corrected rolling-window decision rules.

Protocol: docs/prereg_window_rolling.md.  The script is read-only with respect
to experiment JSON/CSV files and writes only reports/window_rolling_conclusion.md.
A manifest path may be supplied to avoid silently selecting an obsolete run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/window_rolling_conclusion.md"
BASE = "meta_prior_lagged_91m"
MAIN = "recent_window_prior"
FIXED_SEEDS = (42, 43, 44, 45)


def latest_manifest() -> Path:
    report_root = ROOT / "reports"
    cands = [
        p for p in report_root.glob("**/window_rolling_manifest_*.json")
        if "smoke" not in str(p).lower()
    ]
    if not cands:
        # Legacy experiment manifests are accepted only if load_runs verifies
        # the P0 algorithm record below.
        cands = [
            p for p in report_root.glob("**/manifest_*.json")
            if "smoke" not in str(p).lower()
        ]
    if not cands:
        raise SystemExit(
            "no corrected formal manifest found; run experiment_window_rolling.py "
            "with --out-dir reports/bench_window_rolling_p0"
        )
    return cands[-1]


def _resolve(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else ROOT / path


def load_runs(manifest: dict) -> dict:
    """Load arm micro means and per-seed paired macro deltas.

    Runner summaries pool all seeds, so arm Top-3 is micro.  A paired delta is
    computed separately within each seed and then averaged across seeds (macro).
    The four seed deltas are not four independent decision sets.
    """
    declared_seeds = [int(s) for s in manifest.get("seeds", [])]
    if declared_seeds != list(FIXED_SEEDS):
        raise ValueError(f"formal run must use seeds {list(FIXED_SEEDS)}, got {declared_seeds}")
    runs: dict[str, dict] = {}
    for oid, meta in manifest["runs"].items():
        report_path = _resolve(meta["json"])
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report_manifest = report["manifest"]
        seeds = [int(s) for s in report_manifest["seeds"]]
        if seeds != declared_seeds:
            raise ValueError(f"{oid}: seed list differs from experiment manifest")
        if int(report_manifest["cli"].get("recent_window_days", 60)) != 60:
            raise ValueError(f"{oid}: recent window is not fixed at 60 days")
        algorithm_records = report_manifest["algorithms"]
        names = [a["name"] if isinstance(a, dict) else str(a) for a in algorithm_records]
        for required in (BASE, MAIN):
            if required not in names:
                raise ValueError(f"{oid}: missing required arm {required}")
        main_record = next(
            a for a in algorithm_records
            if (a["name"] if isinstance(a, dict) else str(a)) == MAIN
        )
        if (
            "Laplace" not in main_record["description"]
            or "no full-corpus" not in main_record.get("caveats", "")
        ):
            raise ValueError(f"{oid}: predates P0 Laplace/window-only fix")

        per_seed_deltas: dict[int, float] = {}
        per_seed_ci: dict[int, tuple[float, float]] = {}
        for seed in seeds:
            paired = report["paired_comparisons"][str(seed)][MAIN]["top3"]
            d = float(paired["delta"])
            lo, hi = (float(x) for x in paired["ci"])
            if not all(math.isfinite(x) for x in (d, lo, hi)):
                raise ValueError(f"{oid} seed {seed}: non-finite paired Top-3 result")
            if not (lo <= d <= hi):
                raise ValueError(f"{oid} seed {seed}: delta lies outside its CI")
            per_seed_deltas[seed] = d
            per_seed_ci[seed] = (lo, hi)

        csvs = sorted(report_path.parent.glob(f"{report_path.stem}_per_decision.csv"))
        if len(csvs) != 1:
            raise ValueError(f"{oid}: expected one matching per-decision CSV, got {len(csvs)}")
        import pandas as pd

        df = pd.read_csv(csvs[0])
        required_cols = {"algorithm", "decision_id", "series_id", "top3"}
        if not required_cols.issubset(df.columns):
            raise ValueError(f"{oid}: per-decision CSV lacks provenance columns {required_cols}")
        # The current runner emits one pooled copy of each decision despite
        # four deterministic seeds.  Count unique decisions, never 4N rows.
        unique_decisions = int(df["decision_id"].nunique())
        unique_series = int(df["series_id"].nunique())
        if unique_decisions != int(report_manifest["tasks"]["n_decisions"]):
            raise ValueError(f"{oid}: decision count does not match runner manifest")
        arm_micro = {
            name: float(report["multi_seed"][f"{name}.top3"]["mean"])
            for name in (BASE, MAIN)
        }
        pooled = {
            name: float(df.loc[df["algorithm"] == name, "top3"].mean())
            for name in (BASE, MAIN)
        }
        for name in (BASE, MAIN):
            if not math.isclose(pooled[name], arm_micro[name], abs_tol=1e-12):
                raise ValueError(f"{oid}: pooled CSV does not match runner arm micro mean")
        delta_macro = float(_mean([per_seed_deltas[s] for s in seeds]))
        ci_low = min(per_seed_ci[s][0] for s in seeds)
        ci_high = max(per_seed_ci[s][1] for s in seeds)
        deterministic = len(set(round(v, 14) for v in per_seed_deltas.values())) == 1
        runs[oid] = {
            "start": meta["start"],
            "end": meta["end"],
            "as_of": meta["as_of"],
            "n_decisions": unique_decisions,
            "n_series": unique_series,
            "arm_micro": arm_micro,
            "delta_macro": delta_macro,
            "ci": (ci_low, ci_high),
            "per_seed_delta": per_seed_deltas,
            "per_seed_ci": per_seed_ci,
            "deterministic": deterministic,
            "csv": csvs[0],
            "json": report_path,
        }
    return runs


def _mean(values: list[float]) -> float:
    # Kept local so the reporting script has no unconditional numpy dependency.
    return sum(values) / len(values)


def delta(run: dict) -> tuple[float, tuple[float, float]]:
    return float(run["delta_macro"]), run["ci"]


def _fmt_ci(ci: tuple[float, float]) -> str:
    lo, hi = ci
    return f"[{lo:+.4f},{hi:+.4f}]"


def _post_hoc_rows(order: list[str], runs: dict) -> list[tuple[str, str, float, int, int]]:
    import pandas as pd

    rows: list[tuple[str, str, float, int, int]] = []
    for oid in order:
        all_rows = pd.read_csv(runs[oid]["csv"])
        # One row per decision: seed repeats are deterministic checks, not
        # additional observations in this descriptive stratum.
        df = all_rows[all_rows["algorithm"] == MAIN].drop_duplicates("decision_id")
        base = all_rows[all_rows["algorithm"] == BASE].drop_duplicates("decision_id")
        base = base[base["algorithm"] == BASE].drop_duplicates("decision_id")
        joined = df[["decision_id", "bo", "league_id"]].set_index("decision_id")
        joined["d"] = df.set_index("decision_id")["top3"] - base.set_index("decision_id")["top3"]
        for bo, grp in joined.groupby("bo"):
            rows.append((
                oid,
                f"BO{bo}",
                float(grp["d"].mean()),
                int(len(grp)),
                int(grp["league_id"].nunique()),
            ))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=None)
    args = parser.parse_args(argv)
    mpath = (args.manifest or latest_manifest()).resolve()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    runs = load_runs(manifest)
    order = [o["id"] for o in manifest["origins"]]
    if order != ["O1", "O2", "O3", "O4"] or set(runs) != set(order):
        raise ValueError("formal report requires exactly O1..O4")

    lines: list[str] = [
        "# Q1 结果：近期窗口优势的跨起点复现（DIAGNOSTIC ONLY）",
        "",
        f"> P0 修订预注册：[prereg_window_rolling.md](../docs/prereg_window_rolling.md)。"
        f"manifest：`{mpath.relative_to(ROOT).as_posix()}`。",
        "> **结论权限**：dataset_quality=degraded（审计项 1 blocked），本结果仅供诊断，"
        "不得作 ACTIVE 主结论、不得改部署；指标是与重建教练动作的一致率，不是胜率。",
        "",
        "## 0. P0 有效性与统计口径",
        "",
        "- `recent_window_prior` 仅用严格 `[as_of−60d, as_of)` 的 pick/ban 计数做 "
        "Laplace（+1）平滑，不读取 `heroes.parquet` 全语料静态率。",
        "- 91m 基线 snapshot ≤ as_of−2d；静态 `meta_prior` 仍为有全语料泄漏的 sanity 臂，"
        "不参与判定。本报告不声称整个 harness 无未来信息。",
        "- 原 2026-11-22 的 O1–O4 结果因上述泄漏作废。其原始预注册 H1 历史判定为 "
        "**no_evidence / 未通过**（O2 Δ=-0.0019），该历史记录不因本次修复而改写。",
        "- 2026-11-24 重跑使用同一决策集，4 seeds 是确定性检查，不是 4 倍决策或独立重复证据。",
        "- 下面的 supported/no_evidence 只适用于**审计后、重跑前修改的 P0 协议**；"
        "这是 DIAGNOSTIC 复现，不得表述为原始预注册 H1 被挽救或得到正式确认。",
        "",
        "## 1. 逐起点结果",
        "",
        "arm Top-3 为全部 seed 逐决策命中的 **micro** 均值；ΔTop-3 为逐 seed "
        "`recent−meta` 再平均的 **macro** 配对差。CI 为 4 个 seed 的系列赛 cluster "
        "bootstrap 区间包络 `[min(low), max(high)]`。",
        "",
        "| 起点 | test 窗口 | 决策数 | 大场数 | meta Top-3 (micro) | recent Top-3 (micro) | ΔTop-3 (macro) | 95% CI 包络 | CI 下界>0 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    ci_positive = 0
    all_positive = True
    for oid in order:
        r = runs[oid]
        d, (lo, hi) = delta(r)
        ok = lo > 0
        ci_positive += int(ok)
        all_positive &= bool(d > 0)
        lines.append(
            f"| {oid} | {r['start'][:10]}..{r['end'][:10]} | {r['n_decisions']:,} | "
            f"{r['n_series']:,} | {r['arm_micro'][BASE]:.3f} | "
            f"{r['arm_micro'][MAIN]:.3f} | {d:+.4f} | {_fmt_ci((lo, hi))} | "
            f"{'是' if ok else '否'} |"
        )

    h1 = all_positive and ci_positive >= 3
    lines += [
        "",
        f"**H1（P0 修订协议，DIAGNOSTIC）**：4/4 起点 macro delta > 0 = {all_positive}；"
        f"CI 包络下界>0 的起点 = {ci_positive}/4。",
        f"→ **{'supported' if h1 else 'no_evidence'}**"
        "（按预注册 §5：任一点估计为负即不通过；不得事后换窗口抢救）。",
        "",
        "### 逐 seed cluster bootstrap（macro delta）",
        "",
        "| 起点 | seed 42 Δ [CI] | seed 43 Δ [CI] | seed 44 Δ [CI] | seed 45 Δ [CI] | 4 seed 完全一致 |",
        "|---|---|---|---|---|---|",
    ]
    for oid in order:
        r = runs[oid]
        cells = [
            f"{r['per_seed_delta'][s]:+.4f} {_fmt_ci(r['per_seed_ci'][s])}"
            for s in FIXED_SEEDS
        ]
        lines.append(
            f"| {oid} | {' | '.join(cells)} | {'是' if r['deterministic'] else '否'} |"
        )

    lines += ["", "## 2. H2（增长性）", ""]
    d1, ci1 = delta(runs[order[0]])
    dn, cin = delta(runs[order[-1]])
    growth = dn - d1
    se1 = (ci1[1] - ci1[0]) / (2 * 1.96)
    sen = (cin[1] - cin[0]) / (2 * 1.96)
    se = math.sqrt(se1 ** 2 + sen ** 2)
    glo, ghi = growth - 1.96 * se, growth + 1.96 * se
    consecutive = [delta(runs[b])[0] - delta(runs[a])[0] for a, b in zip(order, order[1:])]
    nonneg = sum(1 for x in consecutive if x >= 0)
    h2 = growth > 0 and glo > 0 and nonneg >= 3
    lines += [
        f"- Δ(O4) − Δ(O1) = {growth:+.4f}，近似 95% CI [{glo:+.4f},{ghi:+.4f}]"
        "（两独立决策集 bootstrap SE 合成，近似口径）。",
        f"- 相邻三段 macro delta 差值：{', '.join(f'{x:+.4f}' for x in consecutive)}；"
        f"非负 {nonneg}/3。",
        f"→ H2 **{'supported' if h2 else 'no_evidence'}**。",
        "",
        "## 3. O4 sanity anchor",
        "",
        "原 +13pp anchor 是 recent vs 有泄漏的静态 `meta_prior`，不是本协议主基线 "
        "`meta_prior_lagged_91m`。P0 修复后不能假定原 anchor 仍成立；应以本次重跑数值为准。",
        "",
        f"本次 O4：recent Top-3 (micro)={runs['O4']['arm_micro'][MAIN]:.3f} / "
        f"lagged meta Top-3 (micro)={runs['O4']['arm_micro'][BASE]:.3f}；"
        f"ΔTop-3 (macro)={runs['O4']['delta_macro']:+.4f}。",
        "",
        "## 4. 边界",
        "",
        "- 教练动作标签按 `build_sequence` 模板重建，连选块内顺序不可辨。",
        "- 起点间赛制/阶段构成不同，Δ 的变化不能纯归因于版本漂移。",
        "- `recent_window_prior` 是浅频率先验，不是部署 selector；本实验只测机制跨期稳定性。",
        "- 版本契约未认证（dataset degraded / 审计项 1 blocked）；结果不得进入 ACTIVE 排行榜。",
        "- BLIND（2026-11 forward）本轮未运行，保留给契约修复后的正式验证。",
        "- 4 seeds 对频率先验是确定性检查；CI 包络不构成跨 seed 的额外独立证据。",
        "",
        "## 5. 事后探索（不参与任何判定）",
        "",
    ]
    try:
        rows = _post_hoc_rows(order, runs)
    except Exception as exc:  # descriptive only, never affects the verdict
        lines.append(f"（分层数据不可用：{exc}）")
    else:
        if rows:
            lines += [
                "每个决策只计一次（去除确定性 seed 重复）。",
                "",
                "| 起点 | 赛制 | ΔTop-3（BO5/BO7 分层） | 决策数 | 赛事数 |",
                "|---|---|---:|---:|---:|",
            ]
            for oid, bo, dmean, n, nl in rows:
                lines.append(f"| {oid} | {bo} | {dmean:+.4f} | {n:,} | {nl} |")
    lines.append("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {OUT}")
    print(f"[report] H1={'supported' if h1 else 'no_evidence'} H2={'supported' if h2 else 'no_evidence'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
