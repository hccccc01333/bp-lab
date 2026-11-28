"""Run the 8 hero-rework variants in BP Research Lab V1 and write the report.

Usage (from the project root)::

    python scripts/research_rework_variants.py              # full 160/500/42 run
    python scripts/research_rework_variants.py --report-only  # rebuild report from archives

Only ``research/`` and ``reports/research_lab/`` are written.  The 5-file
archive contract of the standard runner is reused verbatim.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from research.core.interfaces import Prediction  # noqa: E402
from research.datasets.rework_variants import VARIANTS  # noqa: E402
from research.experiments.rework_runner import (  # noqa: E402
    N_BOOT,
    SAMPLE,
    SEED,
    reference_bundle,
    run_all,
    variant_config,
)

OUT_DIR = ROOT / "reports" / "research_lab"
REPORT = OUT_DIR / "rework_variants_comparison.md"
MISSING = "—"

A_SERIES = [
    ("A01", "BP-A-REC-001", "Frequency / Markov"),
    ("A02", "BP-A-REC-002", "LightGBM Ranking"),
    ("A03", "BP-A-REC-003", "Hero Embedding + Linear"),
    ("A04", "BP-A-REC-004", "Two-Tower"),
    ("A05", "BP-A-REC-005", "Transformer"),
    ("A06", "BP-A-REC-006", "v29np (deployed reference)"),
]


def _read(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return MISSING
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _ci_text(comparison: Mapping[str, Any] | None) -> str:
    if not comparison:
        return MISSING
    ci = comparison.get("ci")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        try:
            return f"[{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]"
        except (TypeError, ValueError):
            return MISSING
    return MISSING


def _record_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rework: list[dict[str, Any]] = []
    for key, variant in VARIANTS.items():
        eid = variant_config(variant)["experiment_id"]
        rec = _read(OUT_DIR / eid / "metrics.json")
        rework.append({"key": key, "variant": variant, "record": rec, "eid": eid})
    baseline: list[dict[str, Any]] = []
    for key, eid, label in A_SERIES:
        baseline.append(
            {"key": key, "label": label, "record": _read(OUT_DIR / eid / "metrics.json")}
        )
    return rework, baseline


def _protocol_lines() -> list[str]:
    return [
        "# BP Research Lab V1 — 8 个 hero-rework 数据变体的统一 benchmark 对照",
        "",
        "> **DATA vs RESULTS 分列。** 本节所有数字来自 BP Research Lab V1 的统一协议；",
        "> `reports/bc_rework/summary.md` 与 `reports/outcome_rework/summary.md` 是 game-level",
        "> 口径的另一条研究线，**不与本表混算、不互相引用指标**。未运行的模型写 `—`，绝不填 0。",
        "",
        "## 0. 协议（与 A01–A06 逐项一致）",
        "",
        "| 项目 | 取值 |",
        "| --- | --- |",
        "| 任务接口 | `coach_prediction` / `BPPolicy.fit+predict` |",
        "| 数据版本 / 切分 | `bp_dataset_v1` / `forward_v1` |",
        "| 规则集 | `kpl_global_bp`（跨局 Fearless + 第七局盲选） |",
        "| 时间切分 | train `<2026-09-01`，val `2026-09..10`，test `2026-10-01..11-01`，forward `2026-11`（保留盲测） |",
        "| 候选池 | `full_legal_pool`，全部臂 `candidate_coverage=1.0` |",
        "| 样本预算 | train/val/test 各 160 手（`--sample 160`），`max_train_tasks=4000` |",
        "| 随机性 | seed=42，聚类 bootstrap `n_boot=500`，`series_id` 聚类 + 符号检验 |",
        "| 主指标 | Top-3；同时报告 Top-1/Top-5、NLL、Brier、ECE、覆盖率 |",
        "| 配对基线 | 归档的 A01（`BP-A-REC-001`）在同一 160 手 test 上的预测；不重拟合、不填 0 |",
        "| 统一载体 | A01 Frequency/Markov（确定性）；**唯一变化是训练语料及其声明的逐手调整** |",
        "",
        "评测集固定为 A01 归档的 160 手 2026-10 决策（decision_id 逐条核对一致）。",
        "因此配对差只反映训练侧差异，不受各语料 test 采样波动影响。",
        "hero/soft 变体不改动 test 的合法动作空间：LEGACY/权重只在训练侧生效，",
        "否则会破坏 `full_legal_pool` 的可比性。",
        "",
        "## 1. 载体算法选择说明",
        "",
        "只跑 **一个** 固定算法（A01 频率 + Markov）作为载体：它无随机优化、",
        "无 LightGBM/sklearn 后端漂移，且在默认参数下逐位复现已归档 A01",
        "（R01 的 Top-1/3/5 = 0.0813/0.1250/0.2438，配对差 0，见下表）。",
        "若同时换算法和语料，小样本下的差异无法归因；A02 的排序器引入额外随机性，",
        "不适合做单变量语料对照。模型的 mask/权重支持是显式 fit 参数，",
        "不是对列或权重的静默忽略（见 `research/methods/statistical/rework_frequency.py`）。",
        "",
    ]


def _variant_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 2. 八个变体：数据与判定",
        "",
        "| ID | 实验 ID | validity | 语料文件 | 处理 | 有效局数 | 丢弃局数 | train/val/test 决策 | 状态 / 判定 |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for item in rows:
        rec = item["record"] or {}
        variant = item["variant"]
        audit = rec.get("validity_audit") or {}
        n = int(audit.get("n_games") or 0) or None
        dropped = rec.get("n_games_dropped")
        statuses = f"`{rec.get('status', MISSING)}` / `{rec.get('verdict', MISSING)}`"
        lines.append(
            "| {key} | {eid} | `{val}` | `{path}` | {adj} | {n} | {drop} | {t}/{v}/{s} | {st} |".format(
                key=item["key"].upper(),
                eid=item["eid"],
                val=variant.validity,
                path=variant.games_path.name,
                adj=variant.adjustment,
                n=_fmt(n, 0) if n else MISSING,
                drop=_fmt(dropped, 0) if dropped is not None else MISSING,
                t=_fmt(rec.get("n_train"), 0),
                v=_fmt(rec.get("n_val"), 0),
                s=_fmt(rec.get("n_test"), 0),
                st=statuses,
            )
        )
    lines.extend(["", "未归档（未运行）的变体所有指标为 `—`。", ""])
    return lines


def _result_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 3. 结果：Top-1/3/5、NLL、覆盖率、配对差与 95% CI",
        "",
        "配对差 = 本变体 Top-3 − 归档 A01（tier_b）Top-3；CI 为 39 个 series 聚类的 bootstrap 95% 区间。",
        "",
        "| 变体 | Top-1 | Top-3 | Top-5 | NLL | 候选覆盖率 | ΔTop-3 vs A01 [95% CI] | 聚类 | 符号检验 p | 判定 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for item in rows:
        rec = item["record"] or {}
        comp = rec.get("comparison") or {}
        sign = comp.get("sign_test") or {}
        lines.append(
            "| {key} ({eid}) | {t1} | {t3} | {t5} | {nll} | {cov} | {d} {ci} | {cl} | {p} | `{v}` |".format(
                key=item["key"].upper(),
                eid=item["eid"],
                t1=_fmt(rec.get("top1")),
                t3=_fmt(rec.get("top3")),
                t5=_fmt(rec.get("top5")),
                nll=_fmt(rec.get("nll"), 3),
                cov=_fmt(rec.get("candidate_coverage"), 3),
                d=_fmt(comp.get("delta")),
                ci=_ci_text(comp),
                cl=_fmt(comp.get("n_clusters"), 0),
                p=_fmt(sign.get("p")),
                v=rec.get("verdict", MISSING) if rec else MISSING,
            )
        )
    lines.append("")
    return lines


def _leaderboard_table(rows: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> list[str]:
    lines = [
        "## 4. 与 A01–A06 排行榜的同口径比较",
        "",
        "A01–A06 数字直接读自 `reports/research_lab/BP-A-REC-00{1..6}/metrics.json`；",
        "R01–R08 是本次归档。两者共享同一 test 分、同一 A01 配对基线、同一聚类 bootstrap。",
        "",
        "| 实验 | 算法 / 语料 | Top-3 | ΔTop-3 vs A01 [95% CI] | 覆盖率 | 判定 |",
        "| --- | --- | ---: | --- | ---: | --- |",
    ]
    for item in baseline:
        rec = item["record"] or {}
        comp = rec.get("comparison") or {}
        delta = comp.get("delta")
        ci = _ci_text(comp)
        if not rec:
            delta_text = MISSING
        elif item["key"] == "A01":
            ci_text = _ci_text(comp)
            d = comp.get("delta")
            delta_text = (
                "基线（vs uniform " + f"{float(d):+.4f} {ci_text}" + "）"
                if d is not None else "基线（vs uniform）"
            )
        elif delta is None:
            delta_text = MISSING
        else:
            delta_text = f"{float(delta):+.4f} {ci}"
        lines.append(
            "| {key} | {label} | {t3} | {d} | {cov} | `{v}` |".format(
                key=item["key"],
                label=item["label"],
                t3=_fmt(rec.get("top3")) if rec else MISSING,
                d=delta_text,
                cov=_fmt(rec.get("candidate_coverage"), 3) if rec else MISSING,
                v=rec.get("verdict", MISSING) if rec else MISSING,
            )
        )
    for item in rows:
        rec = item["record"] or {}
        comp = rec.get("comparison") or {}
        delta = comp.get("delta")
        delta_text = (
            f"{float(delta):+.4f} {_ci_text(comp)}" if delta is not None else MISSING
        )
        lines.append(
            "| {key} | 载体 A01 / {val} | {t3} | {d} | {cov} | `{v}` |".format(
                key=item["key"].upper(),
                val=item["variant"].validity,
                t3=_fmt(rec.get("top3")) if rec else MISSING,
                d=delta_text,
                cov=_fmt(rec.get("candidate_coverage"), 3) if rec else MISSING,
                v=rec.get("verdict", MISSING) if rec else MISSING,
            )
        )
    lines.extend(
        [
            "",
            "A06 的 `—` 是历史结论：部署对照组无法忠实接线（`pending_reproduction`），",
            "不是 0 分，也不抄受限候选池的 35.6%。",
            "",
        ]
    )
    return lines


def _notes(rows: list[dict[str, Any]]) -> list[str]:
    supported = [r for r in rows if r["record"] and r["record"].get("status") == "ok"]
    unsupported = [r for r in rows if not r["record"] or r["record"].get("status") != "ok"]
    lines = [
        "## 6. 支持情况、失败与边界",
        "",
        f"- 成功跑通 {len(supported)}/8 个变体：" + "、".join(r["key"].upper() for r in supported) + "。",
        f"- 未跑通 {len(unsupported)} 个：" + ("、".join(r["key"].upper() for r in unsupported) if unsupported else "无") + "。",
        "- 标准 V1 runner 仍显式拒绝 hero_mask / soft 类 validity（`NotImplementedError`）；",
        "  只有 `research.experiments.rework_runner` 以 `apply_task_adjustments=True` 打开该通道，",
        "  并把 mask / sample_weight 作为显式 fit 参数传入。LEGACY=0 语料**从不直接喂给 TaskBuilder**",
        "  （否则 hero 0 会被静默换序、标签含义被破坏）。",
        "- 任务缺少 `battle_id`；(match_id, game_no) 在 6 个历史 match_id 上重复 14 行。",
        "  本次用 `research.datasets.rework_variants.stamp_battle_ids` 按该局专家英雄集合与",
        "  语料行 pick/ban 集合的唯一重叠来消歧；无法唯一映射时抛 `NotImplementedError`，不猜。",
        "- 所有 8 个臂共享 `meta_rate_asof_leak=True` 的 V1 已知局限（heroes.parquet 的 pick/ban 率是全历史口径）；",
        "  正向结果最多记为 `supports_improvement`，不能升级为“已验证胜利”。",
        "- 每臂 160 手是管线级烟测规模；CI 较宽，且与 game-level BC/outcome 报告不可比。",
        "",
        "## 7. 归档索引（每实验 5 文件）",
        "",
        "`config.yaml`、`metrics.json`、`predictions.parquet`、`model_metadata.json`、`comparison.md`",
        "位于下列目录：",
        "",
    ]
    for item in rows:
        lines.append(f"- `{item['eid']}/`（{item['key'].upper()} · {item['variant'].validity}）")
    lines.append("")
    return lines


def _load_predictions(eid: str) -> list[Prediction] | None:
    path = OUT_DIR / eid / "predictions.parquet"
    if not path.exists():
        return None
    frame = pd.read_parquet(path)
    return [
        Prediction(
            candidate_ids=tuple(int(x) for x in row.candidate_ids),
            scores=tuple(float(x) for x in row.scores),
            ranking=tuple(int(x) for x in row.ranking),
            latency_ms=float(row.latency_ms),
            candidate_policy=str(row.candidate_policy),
            score_kind=str(getattr(row, "score_kind", "prob")),
        )
        for row in frame.itertuples(index=False)
    ]


def _within_family_table() -> list[str]:
    """Treatment-effect contrasts inside a fixed base corpus."""
    from research.evaluation import paired_compare

    pairs = [
        ("SOFT_B vs HERO_B", "BP-RW-REC-004", "BP-RW-REC-003", "同一全量语料：软降权 vs LEGACY 屏蔽"),
        ("HERO_SOFT_B vs SOFT_B", "BP-RW-REC-005", "BP-RW-REC-004", "同一全量语料：叠加 LEGACY 屏蔽"),
        ("GLOBAL_STRICT_B vs GLOBAL", "BP-RW-REC-007", "BP-RW-REC-006", "同一全局切点：严格整局作废"),
        ("GLOBAL_HERO_SOFT_B vs GLOBAL", "BP-RW-REC-008", "BP-RW-REC-006", "同一全局切点：LEGACY + 软降权"),
    ]
    tasks = list(reference_bundle(sample=SAMPLE, seed=SEED).test)
    lines = [
        "## 4b. 同一语料家族内部的配对处理效应",
        "",
        "上面的 Δ 全部相对 A01（tier_b），同时包含了「换语料池/时间跨度」与「处理」两类效应。",
        "下表在同一 base corpus 内只改变处理，配对差 A−B 的 CI 直接检验处理本身：",
        "",
        "| 对比 (A vs B) | 含义 | ΔTop-3 [95% CI] | 聚类 | 符号检验 p |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for label, a_id, b_id, meaning in pairs:
        a, b = _load_predictions(a_id), _load_predictions(b_id)
        if a is None or b is None or len(a) != len(tasks) or len(b) != len(tasks):
            lines.append(f"| {label} | {meaning} | {MISSING} | {MISSING} | {MISSING} |")
            continue
        cmp = paired_compare(
            preds_a=a, preds_b=b, tasks=tasks, metric="top3", n_boot=N_BOOT, seed=SEED
        )
        sign = cmp.get("sign_test") or {}
        lines.append(
            "| {label} | {meaning} | {d:+.4f} {ci} | {cl} | {p} |".format(
                label=label,
                meaning=meaning,
                d=float(cmp["delta"]),
                ci=_ci_text(cmp),
                cl=_fmt(cmp.get("n_clusters"), 0),
                p=_fmt(sign.get("p")),
            )
        )
    lines.extend(
        [
            "",
            "判定说明：Lab 规则对「CI 不跨 0 但方向为负」仍记 `no_gain`，方向只写在 CI 里，不另设「有害」标签。",
            "",
            "注意：A01 归档里的 `unfiltered` 敏感性结果（同一 test、只换训练语料，Top-3=0.18125）",
            "与本表的全量语料臂共享 base corpus，但它没有逐手预测归档，因此只能作为点估计对照，",
            "不能进入配对 CI 表。",
            "",
        ]
    )
    return lines


def _interpretation() -> list[str]:
    return [
        "## 5. 关键结论与混淆因素",
        "",
        "1. **载体可复现**：R01 用 A01 算法 + tier_b 语料逐位复现归档 A01（Top-1/3/5、NLL 完全一致，",
        "   配对差 0）。因此后续 R02–R08 的差异只来自训练侧。",
        "2. **相对 A01 的多数正向判定不等于「清洗有效」**：tier_a 与三个 global 臂的训练日期跨度是",
        "   2025-08/09→2026-08（见各归档 `leakage_audit.split_ranges.train`），而 A01 tier_b 的训练跨度是",
        "   2023-05→2026-08；语料池更接近 2026-10 的 test，会天然抬高 Top-3。全量语料臂（HERO_B/SOFT_B/HERO_SOFT_B）",
        "   的 +0.09~+0.12 也主要复现了 A01 已有敏感性结论：unfiltered 训练让同一干净 test 的 Top-3 从",
        "   0.1250 升到 0.18125（+0.0562）。**这是数据池/时间跨度效应，不是重做清洗带来的收益**。",
        "3. **同一 base corpus 内的处理效应才是清洗本身**：见 4b 表。LEGACY 屏蔽在全量语料上几乎没有",
        "   额外增益（与 unfiltered 点估计 0.18125 持平）；软降权有小幅点估计提升；全局切点上叠加处理",
        "   也未超过单纯 global。",
        "4. **严格过滤并非免费收益**：GLOBAL_STRICT_B 相对 A01 只有 +0.0495 且 CI 跨 0（`no_gain`），",
        "   绝对 Top-3 0.1562 明显低于 GLOBAL 的 0.2062；这与 game-level 报告「过滤付出样本量代价」",
        "   方向一致，但**数字不可与 game-level 报告互比**。",
        "5. **正向判定仍带 V1 局限**：所有臂共享 `meta_rate_asof_leak=True`；每臂仅 160 手、39 个聚类；",
        "   判定为 `supports_improvement` 只表示在本协议下配对 CI 不跨 0，不能升级为已验证胜利。",
        "",
    ]


def build_report() -> str:
    rows, baseline = _record_rows()
    lines: list[str] = []
    lines.extend(_protocol_lines())
    lines.extend(_variant_table(rows))
    lines.extend(_result_table(rows))
    lines.extend(_leaderboard_table(rows, baseline))
    lines.extend(_within_family_table())
    lines.extend(_interpretation())
    lines.extend(_notes(rows))
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true", help="rebuild report from archives")
    args = parser.parse_args()
    if not args.report_only:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        results = run_all(OUT_DIR, sample=SAMPLE, n_boot=N_BOOT, seed=SEED)
        for rec in results:
            print(
                f"[run] {rec['experiment_id']} {rec['variant_key']}: "
                f"status={rec['status']} verdict={rec['verdict']} "
                f"top3={rec.get('top3', MISSING)} "
                f"delta={(rec.get('comparison') or {}).get('delta', MISSING)} "
                f"reason={rec.get('failure_reason') or '-'}"
            )
    REPORT.write_text(build_report(), encoding="utf-8")
    print(f"[report] wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
