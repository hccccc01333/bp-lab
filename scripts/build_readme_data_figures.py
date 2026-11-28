"""Rebuild the data figures embedded in README.md.

All charts are drawn from local project data or from already-published audit
reports (constants below are annotated with their source).  Outputs are SVG
with text converted to paths, so they render consistently in any Markdown
viewer without extra fonts.

Run:
    python -I scripts/build_readme_data_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "path",
    "font.size": 11,
    "axes.edgecolor": "#cbd5e1",
    "axes.labelcolor": "#334155",
    "text.color": "#0f172a",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
})

NAVY = "#0f172a"
BLUE = "#2563eb"
SKY = "#0ea5e9"
AMBER = "#f59e0b"
SLATE = "#94a3b8"
TEAL = "#0d9488"
GREEN = "#059669"
RED = "#dc2626"
GRID = "#e2e8f0"


def style(ax, title: str, subtitle: str, fig=None) -> None:
    if fig is not None:
        fig.text(0.085, 0.955, title, fontsize=15, fontweight="bold", color=NAVY)
        fig.text(0.085, 0.918, subtitle, fontsize=9.5, color="#64748b")
        fig.subplots_adjust(top=0.84)
    else:
        ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=NAVY, pad=32)
        ax.text(0, 1.08, subtitle, transform=ax.transAxes, fontsize=9.5, color="#64748b")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    path = OUT / name
    fig.savefig(path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[out] {path.relative_to(ROOT)}")


def figure_1_volume(games: pd.DataFrame) -> None:
    """Games per year, stacked by best-of format."""
    tab = pd.crosstab(games["date"].dt.year, games["bo"])
    for c in (3, 5, 7, 9):
        if c not in tab:
            tab[c] = 0
    tab = tab[[3, 5, 7, 9]]
    years = [str(y) for y in tab.index]
    colors = {3: SLATE, 5: BLUE, 7: SKY, 9: AMBER}
    labels = {3: "BO3", 5: "BO5", 7: "BO7", 9: "BO9"}

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    bottom = np.zeros(len(years))
    for bo in (3, 5, 7, 9):
        vals = tab[bo].to_numpy()
        ax.bar(years, vals, bottom=bottom, color=colors[bo], label=labels[bo],
               width=0.62, edgecolor="white", linewidth=0.8)
        for i, v in enumerate(vals):
            if v >= 130:
                ax.text(i, bottom[i] + v / 2, str(v), ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        bottom += vals
    for i, total in enumerate(bottom):
        ax.text(i, total + 28, f"{int(total):,}", ha="center", va="bottom",
                fontsize=10, color=NAVY, fontweight="bold")

    style(ax, "数据体量：按年份与赛制 / Data volume by year and format",
          "来源：data/processed/games.parquet · 9,857 局 / 2,571 系列 · 2020-03-18 → 2026-10-27", fig)
    ax.set_ylabel("局数 / Games")
    ax.set_ylim(0, 1850)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.11))
    ax.annotate("2025 起无 BO3；出现少量 BO9\nNo BO3 after 2024; a few BO9s appear",
                xy=(5, 1180), xytext=(4.15, 1720), fontsize=9, color="#b45309",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4))
    save(fig, "data_volume_by_year.svg")


def figure_2_scale() -> None:
    """Order-of-magnitude comparison of local data assets."""
    items = [
        ("91m 逐日对局 / daily rows", 1_133_587, SKY),
        ("有序 BP 决策 / ordered decisions", 185_966, BLUE),
        ("LOTO 8 赛事决策 / decisions", 58_280, TEAL),
        ("有序 bp_list 局 / ordered games", 9_959, GREEN),
        ("归档对局 / archived games", 9_857, BLUE),
        ("meta 快照 / daily snapshots", 822, AMBER),
    ]
    items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    y = np.arange(len(items))
    ax.barh(y, [v for _n, v, _c in items], color=[c for _n, _v, c in items],
            height=0.6, edgecolor="white")
    ax.set_yticks(y, [n for n, _v, _c in items], fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(300, 3_000_000)
    for i, (_n, v, _c) in enumerate(items):
        ax.text(v * 1.2, i, f"{v:,}", va="center", fontsize=10,
                color=NAVY, fontweight="bold")
    style(ax, "数据资产量级 / Scale of local data assets",
          "对数刻度 · 有序决策与逐日对局是两个不同层级的样本 / Log scale; ordered decisions and daily rows differ by orders of magnitude", fig)
    ax.set_xlabel("样本数（对数刻度）/ Sample size (log scale)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    save(fig, "data_scale.svg")


def figure_3_loto() -> None:
    """Eight tournaments used by the LOTO protocol."""
    # Source: docs/selector_loto_protocol.md §2
    rows = [
        ("25 春 / Spring", 572, 11_360, SLATE),
        ("25 夏 / Summer", 558, 11_160, SLATE),
        ("25 年总 / Annual", 233, 4_500, SLATE),
        ("25 冬杯 / Winter", 168, 2_880, SLATE),
        ("26 春 / Spring", 569, 11_380, TEAL),
        ("26 挑战者杯 / Challenger", 182, 2_800, TEAL),
        ("26 夏 / Summer", 555, 10_900, TEAL),
        ("26 年总 / Annual", 165, 3_300, TEAL),
    ]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    y = np.arange(len(rows))
    ax.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=0.58,
            edgecolor="white")
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    for i, (_n, games, dec, _c) in enumerate(rows):
        ax.text(games + 12, i, f"{games} 局 · {dec:,} 决策", va="center",
                fontsize=9.5, color=NAVY)
    style(ax, "LOTO 评估切分：8 个赛事 / Tournament-level splits",
          "每折 6 训练 + 1 验证 + 1 测试；配对差值 + 赛事级 bootstrap / 6 train + 1 val + 1 test per fold", fig)
    ax.set_xlabel("局数 / Games")
    ax.set_xlim(0, 820)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.text(0.99, -0.16,
            "灰 = 2025 赛事，青 = 2026 赛事 · n = 3,002 局 / 58,280 决策",
            transform=ax.transAxes, ha="right", fontsize=9, color="#64748b")
    save(fig, "data_loto_splits.svg")


def figure_4_ceiling() -> None:
    """Empirical Top-1 reachability band per BP step (dev2)."""
    # Source: reports/dev2_summary.md (LOO-mode lower bound; collision-rate upper bound, K=133)
    steps = np.arange(0, 10)
    lower = np.array([0.225, 0.359, 0.124, 0.169, 0.161, 0.050, 0.058, 0.065, 0.070, 0.080])
    upper = np.array([0.435, 0.527, 0.278, 0.331, 0.362, 0.170, 0.183, 0.196, 0.210, 0.230])
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.fill_between(steps, lower, upper, color=BLUE, alpha=0.13, label="可达区间 / reachable band")
    ax.plot(steps, lower, color=GREEN, lw=2.2, marker="o", ms=5, label="LOO 下界 / lower bound")
    ax.plot(steps, upper, color=AMBER, lw=2.2, marker="s", ms=5, label="碰撞率上界 / upper bound")
    ax.axhline(0.295, color=SLATE, ls="--", lw=1.5)
    ax.axhline(0.235, color="#cbd5e1", ls="--", lw=1.5)
    ax.text(9.4, 0.300, "selector ban 0.295", color="#475569", fontsize=9, ha="right")
    ax.text(9.4, 0.240, "selector pick 0.235", color="#64748b", fontsize=9, ha="right")
    ax.annotate("G1 首手下界 36.65%\nFirst-pick lower bound",
                xy=(0, 0.3665), xytext=(0.9, 0.52), fontsize=9.5, color=GREEN,
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))
    ax.annotate("首 Ban 可达 [0.225, 0.435]\n其他步的区间更宽 / Wider elsewhere",
                xy=(0, 0.435), xytext=(2.1, 0.60), fontsize=9.5, color="#b45309",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3))
    style(ax, "决策步的可达 Top-1 区间 / Reachable Top-1 by draft step",
          "来源：reports/dev2_summary.md · 185,966 决策；下界 = LOO-mode，上界 = 碰撞率 K=133", fig)
    ax.set_xlabel("BP 步号 / Draft step")
    ax.set_ylabel("Top-1 准确率 / Top-1 accuracy")
    ax.set_ylim(0, 0.68)
    ax.set_xticks(steps)
    ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    save(fig, "data_decision_ceiling.svg")


def figure_5_quality(heroes: pd.DataFrame, games: pd.DataFrame) -> None:
    """Data-quality KPI panel from published audits."""
    recent = games[games["date"] >= "2025-01-01"]
    used = set(int(h) for arr in recent["picks_blue"] for h in arr)
    used |= set(int(h) for arr in recent["picks_red"] for h in arr)
    kpis = [
        ("0.093%", "同队重复 Pick / within-team repeats", "92 / 98,530 picks", BLUE),
        ("123/123", "Ban 顺序审计通过 / ban-order audit", "127 局有序 bp_list", GREEN),
        ("75/123", "Pick 顺序完全一致 / exact pick order", "其余 48 局仅块内互换", TEAL),
        ("76/356", "BO7 G7 缺失 / missing blind game", "打到 3-3 但只录 6 局", AMBER),
        ("2/9,857", "阵营方向例外 / orientation exceptions", "camp1 ≠ blue", SLATE),
        (f"{len(used)}/{len(heroes)}", "2025+ 英雄覆盖 / hero coverage", "2025 年后出场英雄", SKY),
    ]
    fig, ax = plt.subplots(figsize=(11, 5.4))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.axis("off")
    fig.text(0.085, 0.955, "数据质量快照 / Data quality snapshot",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：docs/sequence_audit.md、docs/ban_pool_rule_audit.md、docs/data_orientation_audit.md、games.parquet",
             fontsize=9, color="#64748b")
    for idx, (big, label, sub, color) in enumerate(kpis):
        col, row = idx % 3, idx // 3
        x, y = 0.03 + col * 0.99, 1.86 - row * 0.93
        box = FancyBboxPatch((x, y - 0.76), 0.92, 0.76,
                             boxstyle="round,pad=0.012,rounding_size=0.03",
                             linewidth=1.2, edgecolor=color, facecolor="white")
        ax.add_patch(box)
        ax.add_patch(FancyBboxPatch((x, y - 0.09), 0.92, 0.09,
                                    boxstyle="round,pad=0.012,rounding_size=0.03",
                                    linewidth=0, facecolor=color, alpha=0.16))
        ax.text(x + 0.04, y - 0.24, big, fontsize=20, fontweight="bold", color=color)
        ax.text(x + 0.04, y - 0.47, label, fontsize=9.5, color=NAVY)
        ax.text(x + 0.04, y - 0.65, sub, fontsize=8.5, color="#64748b")
    save(fig, "data_quality_snapshot.svg")


def figure_6_auc() -> None:
    """Research-metric figure: outcome-prediction AUC landscape."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.4, 5.9), gridspec_kw={"width_ratios": [1.45, 1.0]})
    fig.text(0.085, 0.955, "研究指标 I：胜负预测 AUC / Outcome-prediction AUC",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：reports/experiment_results.md、docs/player_value.md、docs/optimization_vs_imitation.md；虚线 = 随机 0.5",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.80, bottom=0.18, wspace=0.38, left=0.085, right=0.97)

    rows = [
        ("91m 阵容价值 / lineup aid", 0.493, 0.516, SLATE),
        ("5v5 胜负集成 / ensemble", 0.608, 0.608, BLUE),
        ("单局 Elo-only", 0.615, 0.615, SKY),
        ("真实顺序 partial value", 0.616, 0.616, TEAL),
        ("选手条件化 value", 0.6305, 0.6305, GREEN),
        ("系列赛 Elo-only", 0.675, 0.675, AMBER),
        ("系列赛 + 阵容 / + lineup", 0.675, 0.675, "#b45309"),
    ]
    y = np.arange(len(rows))
    for i, (_name, lo, hi, color) in enumerate(rows):
        if hi > lo:
            ax1.plot([lo, hi], [i, i], color=color, lw=6, solid_capstyle="round")
        ax1.plot(hi, i, "o", color=color, ms=7)
        txt = f"{lo:.3f}–{hi:.3f}" if hi > lo else f"{hi:.4f}".rstrip("0")
        ax1.text(hi + 0.008, i, txt, va="center", fontsize=9.5, color=NAVY)
    ax1.set_yticks(y, [r[0] for r in rows], fontsize=9.5)
    ax1.set_xlim(0.47, 0.76)
    ax1.set_ylim(-0.7, len(rows) - 0.3)
    ax1.axvline(0.5, color="#cbd5e1", ls="--", lw=1.3)
    ax1.set_xlabel("AUC")
    ax1.set_title("A. 模型区分度 / Discrimination", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="x", color=GRID, linewidth=0.8)
    ax1.grid(axis="y", visible=False)
    ax1.spines[["top", "right", "left"]].set_visible(False)

    labels = ["教练实际阵容\nCoach actual", "贪心 max-gain\nGreedy max-gain"]
    vals = [0.7743, 0.4902]
    colors = [GREEN, RED]
    bars = ax2.bar([0, 1], vals, color=colors, width=0.52)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.018, f"{v:.4f}",
                 ha="center", fontsize=11, fontweight="bold", color=NAVY)
    ax2.set_xticks([0, 1], labels, fontsize=9.5)
    ax2.set_ylim(0, 0.92)
    ax2.axhline(0.5, color="#cbd5e1", ls="--", lw=1.3)
    ax2.set_ylabel("AUC")
    ax2.set_title("B. 优化器诅咒 / Optimizer's curse", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.grid(axis="x", visible=False)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, "metric_auc_landscape.svg")


def figure_7_top13() -> None:
    """Research-metric figure: Top-1 / Top-3 progress on 2026-10 holdout."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 8.0))
    fig.text(0.085, 0.965, "研究指标 II：专家 Top-1 / Top-3 / Expert agreement",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.932,
             "来源：docs/agent_v9_hardneg.md、docs/agent_v10_lineup.md、docs/agent_v29_wide_pool.md；2026-10 留出（描述性）",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.86, bottom=0.09, hspace=0.48, left=0.10, right=0.96)

    versions = ["v8", "v9", "v12"]
    top1 = [23.94, 24.36, 24.97]
    top3 = [41.30, 42.12, 43.18]
    x = np.arange(len(versions))
    ax1.plot(x, top1, "-o", color=BLUE, lw=2.4, ms=7, label="Top-1")
    ax1.plot(x, top3, "-s", color=TEAL, lw=2.4, ms=7, label="Top-3")
    for i, (a, b) in enumerate(zip(top1, top3)):
        ax1.annotate(f"{a:.2f}", (i, a), xytext=(0, -17),
                     textcoords="offset points", ha="center", fontsize=9.5,
                     color=BLUE, fontweight="bold")
        ax1.annotate(f"{b:.2f}", (i, b), xytext=(0, 9),
                     textcoords="offset points", ha="center", fontsize=9.5,
                     color=TEAL, fontweight="bold")
    ax1.set_xticks(x, versions, fontsize=10)
    ax1.set_ylim(18, 48)
    ax1.set_ylabel("命中率 / Hit rate (%)")
    ax1.set_title("A. BC 基座 / Base agent", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(frameon=False, ncol=2, loc="lower right")
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    names = ["v12+91m meta", "v20 selector", "v21 selector",
             "v24 phase heads", "v25 wide pool", "v29 deployed"]
    vals = [44.85, 46.00, 46.82, 47.18, 47.85, 50.15]
    y = np.arange(len(names))
    colors = [SLATE, SKY, BLUE, TEAL, "#0f766e", GREEN]
    bars = ax2.barh(y, vals, color=colors, height=0.58)
    for b, v in zip(bars, vals):
        ax2.text(v + 0.3, b.get_y() + b.get_height() / 2, f"{v:.2f}%",
                 va="center", fontsize=10, color=NAVY, fontweight="bold")
    ax2.set_yticks(y, names, fontsize=9.5)
    ax2.invert_yaxis()
    ax2.set_xlim(40, 53)
    ax2.set_xlabel("Top-3 命中率 / Top-3 hit (%)")
    ax2.set_title("B. 选择器演进 / Selector progress", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=8)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.grid(axis="y", visible=False)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, "metric_top13_progress.svg")


def figure_8_forest() -> None:
    """Forest plot of published paired deltas with 95% CIs."""
    fig, ax = plt.subplots(figsize=(11.6, 6.6))
    fig.text(0.085, 0.955, "研究指标 III：配对增益与 95% CI / Paired deltas with 95% CI",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：agent_v14/v15、selector_v29、three_ablations_report；单位 pp。绿=通过，红=显著下降，灰=不显著",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.32, right=0.96)

    rows = [
        ("v14 关系特征 / relations", 0.73, 0.09, 1.36, GREEN),
        ("v15 91m meta", 1.27, 0.61, 1.94, GREEN),
        ("v29 宽池+构成 / wide pool", 2.30, 0.79, 3.58, GREEN),
        ("v31 能力（早期 n=332）/ early", 3.60, 1.80, 5.40, AMBER),
        ("v31 能力（复核 n=440）/ recheck", 0.23, -1.10, 1.56, SLATE),
        ("v32 相位 / phase", -0.48, -1.30, 0.34, SLATE),
        ("三消融 + 结构化价值 / value", 0.134, -0.038, 0.313, SLATE),
        ("三消融 + 1-ply 搜索 / search", -1.771, -2.129, -1.430, RED),
    ]
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.errorbar(r[1], i, xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt="o",
                    color=r[4], ms=7, capsize=4, elinewidth=1.8)
    ax.axvline(0, color="#475569", lw=1.4)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlim(-2.9, 7.4)
    for i, r in enumerate(rows):
        sign = "+" if r[1] > 0 else ""
        ax.text(r[3] + 0.16, i, f"{sign}{r[1]:.3f} [{r[2]:.2f},{r[3]:.2f}]",
                va="center", fontsize=9, color=r[4])
    ax.set_xlabel("Top-3 配对差 / Paired Top-3 delta (percentage points)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "metric_paired_deltas_forest.svg")


def figure_9_value_gate_power() -> None:
    """Pre-registered gate: power under injected signal and sample size."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.2),
                                   gridspec_kw={"width_ratios": [1, 1]})
    fig.text(0.085, 0.955, "价值闸门：功效与样本量 / Gate power and sample size",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：reports/value_credibility_a_diagnostics.json · 真实 ΔR² 注入后重调 alpha；通过率 = 预注册五项全过",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.32, left=0.09, right=0.96)

    x = np.arange(3)
    vals = [0.0, 1.33, 1.33]
    bars = ax1.bar(x, vals, color=[SLATE, AMBER, AMBER], width=0.52)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%",
                 ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax1.set_xticks(x, ["ΔR²=0.02", "ΔR²=0.05", "ΔR²=0.10"], fontsize=10)
    ax1.set_ylim(0, 5)
    ax1.set_ylabel("通过率 / Pass rate (%)")
    ax1.set_title("A. 当前 n=188 / Current sample", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    vals2 = [1.33, 9.0, 20.0]
    bars2 = ax2.bar(x, vals2, color=[SLATE, BLUE, GREEN], width=0.52)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%",
                 ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax2.set_xticks(x, ["×1 (188)", "×2 (383)", "×4 (770)"], fontsize=10)
    ax2.set_ylim(0, 24)
    ax2.set_ylabel("通过率 / Pass rate (%)")
    ax2.set_title("B. 样本外推（真实 ΔR²=0.05）/ Sample projection", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, "metric_value_gate_power.svg")


def figure_10_search_results() -> None:
    """B/C exploratory search results, with honest stability panels."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.0),
                             gridspec_kw={"width_ratios": [1, 1, 1.15]})
    fig.text(0.06, 0.95, "探索性搜索 B/C / Exploratory search results",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.06, 0.91,
             "来源：reports/search_b_protocol_results.json、search_c_protocol_results.json · 所有数值均为代理目标，非胜率",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.78, bottom=0.17, wspace=0.42, left=0.06, right=0.97)

    ax = axes[0]
    names = ["greedy", "beam", "PUCT"]
    vals = [0.0563, 0.0519, 0.0509]
    bars = ax.bar(names, vals, color=[GREEN, BLUE, AMBER], width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.0015, f"{v:.4f}",
                ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 0.072)
    ax.set_title("B · V_AUDIT 叶子分（越高越好）", loc="left",
                 fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_ylabel("proxy score")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    labels = ["对手切换\nB", "权重扰动\nB", "权重扰动\nC"]
    vals = [100.0, 27.2, 81.0]
    colors = [GREEN, RED, AMBER]
    bars = ax.bar([0, 1, 2], vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%",
                ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax.set_xticks([0, 1, 2], labels, fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.set_title("稳定性 / Stability", loc="left",
                 fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_ylabel("首选不变比例 (%)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[2]
    delta, lo, hi = 0.0085, -0.0017, 0.0188
    ax.errorbar([delta], [0], xerr=[[delta - lo], [hi - delta]], fmt="o",
                color=BLUE, ms=9, capsize=6, elinewidth=2)
    ax.axvline(0, color="#475569", lw=1.4)
    ax.set_ylim(-1, 1)
    ax.text(delta + 0.0015, 0.42, "+0.0085 [−0.0017, +0.0188]",
            fontsize=10, color=BLUE, fontweight="bold")
    ax.text(0, -0.45, "CI 跨 0", ha="center", fontsize=9.5, color=RED)
    ax.set_yticks([])
    ax.set_xlim(-0.012, 0.030)
    ax.set_title("C · aware − greedy 代理分 (pp)", loc="left",
                 fontsize=10.5, fontweight="bold", color=NAVY, pad=8)
    ax.set_xlabel("proxy margin")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "metric_search_results.svg")


def figure_11_ope() -> None:
    """Why off-policy evaluation is infeasible here."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.1),
                                   gridspec_kw={"width_ratios": [0.85, 1.15]})
    fig.text(0.085, 0.955, "OPE 不可行 / Why OPE fails",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：reports/ope_trajectory_check.json、docs/eval_ope_conclusion.md · 16–20 手连乘使权重跨度达 e^16",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.36, left=0.09, right=0.96)

    ax = ax1
    x = [0, 1]
    ess = [1.30, 1.98]
    bars = ax.bar(x, ess, color=[BLUE, TEAL], width=0.5)
    ax.axhline(165, color=RED, ls="--", lw=1.5)
    ax.text(1.42, 150, "n = 165 局", color=RED, fontsize=9.5, ha="right")
    for b, v in zip(bars, ess):
        ax.text(b.get_x() + b.get_width() / 2, v + 6, f"ESS {v:.2f}",
                ha="center", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xticks(x, ["ban", "pick"], fontsize=10)
    ax.set_ylim(0, 190)
    ax.set_ylabel("有效样本量 / ESS")
    ax.set_title("A. 轨迹级权重崩溃 / Weight collapse", loc="left",
                 fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = ax2
    rows = [("ban 单步 IPS", -0.67, -4.9, 3.4), ("pick 单步 IPS", 2.05, -1.1, 5.0)]
    y = [0, 1]
    for i, (label, d, lo, hi) in enumerate(rows):
        c = RED if d < 0 else GREEN
        ax.errorbar([d], [i], xerr=[[d - lo], [hi - d]], fmt="o",
                    color=c, ms=8, capsize=5, elinewidth=1.8)
        ax.text(hi + 0.22, i, f"{d:+.2f} [{lo:.1f},{hi:.1f}]",
                va="center", fontsize=9.5, color=c)
    ax.axvline(0, color="#475569", lw=1.4)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10)
    ax.set_xlim(-7.5, 9.5)
    ax.set_title("B. 单步 IPS 差值（pp）/ Single-step IPS", loc="left",
                 fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.set_xlabel("估计差 / Estimated delta (pp)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "metric_ope_infeasibility.svg")


def figure_12_calibration() -> None:
    """Selector confidence is real, even though temperature scaling is not."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.1),
                                   gridspec_kw={"width_ratios": [1.2, 0.8]})
    fig.text(0.085, 0.955, "选择器校准 / Selector calibration",
             fontsize=15, fontweight="bold", color=NAVY)
    fig.text(0.085, 0.918,
             "来源：reports/selector_calibration.json · test=2026-10 · 置信度分层准确率",
             fontsize=9, color="#64748b")
    fig.subplots_adjust(top=0.80, bottom=0.16, wspace=0.38, left=0.09, right=0.96)

    cats = ["低 50%\nlow50", "高 50%\nhigh50", "高 90%\nhigh90"]
    ban = [0.1784, 0.4861, 0.7517]
    pick = [0.1849, 0.3675, 0.7730]
    x = np.arange(3)
    w = 0.34
    b1 = ax1.bar(x - w / 2, ban, w, color=BLUE, label="ban")
    b2 = ax1.bar(x + w / 2, pick, w, color=TEAL, label="pick")
    for bars in (b1, b2):
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.018,
                     f"{b.get_height():.1%}", ha="center", fontsize=9.5,
                     color=NAVY, fontweight="bold")
    ax1.set_xticks(x, cats, fontsize=10)
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("Top-1 准确率 / accuracy")
    ax1.set_title("A. 置信度分层 / Confidence buckets", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.legend(frameon=False, ncol=2, loc="upper left")
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.spines[["top", "right"]].set_visible(False)

    ece = [0.0358, 0.0755]
    bars = ax2.bar([0, 1], ece, color=[BLUE, TEAL], width=0.5)
    for b, v in zip(bars, ece):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.4f}",
                 ha="center", fontsize=10, fontweight="bold", color=NAVY)
    ax2.set_xticks([0, 1], ["ban", "pick"], fontsize=10)
    ax2.set_ylim(0, 0.10)
    ax2.set_ylabel("ECE")
    ax2.set_title("B. 期望校准误差 / Calibration error", loc="left",
                  fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.text(0.5, 0.088,
             "temperature scaling ΔNLL≈−0.0009\nCI 跨 0 → 几乎无用",
             ha="center", fontsize=9, color="#b45309")
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.spines[["top", "right"]].set_visible(False)
    save(fig, "metric_selector_calibration.svg")


def figure_13_resource_value() -> None:
    """Cross-game resource value estimates against the MDE threshold."""
    fig, ax = plt.subplots(figsize=(11.8, 5.5))
    fig.text(0.075, 0.955, "跨局资源价值（泄漏修订后）：效应量与检测线 / Resource value vs. MDE (leak-corrected)",
             fontsize=14, fontweight="bold", color=NAVY)
    fig.text(0.075, 0.918,
             "来源：reports/dev1_summary.md（lag=2）、dev4_summary.md、leak_audit.md · 原 win_rate +0.0308 因 91m 快照泄漏已撤回",
             fontsize=8.5, color=RED)
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.28, right=0.96)

    rows = [
        ("热度 presence", 0.0031, -0.0151, 0.0211, SLATE),
        ("赛事胜率 win_rate (lag=2)", 0.0063, -0.0160, 0.0265, SLATE),
        ("原 win_rate（已撤回/泄漏）", 0.0308, 0.0114, 0.0493, "#cbd5e1"),
    ]
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        ax.errorbar([r[1]], [i], xerr=[[r[1] - r[2]], [r[3] - r[1]]],
                    fmt="o", color=r[4], ms=8, capsize=5, elinewidth=1.8)
        ax.text(0.048, i, f"{r[1]:+.4f} [{r[2]:.4f},{r[3]:.4f}]",
                va="center", fontsize=9, color=r[4])
    ax.axvline(0, color="#475569", lw=1.3)
    ax.axvline(0.03, color=RED, ls="--", lw=1.6)
    ax.text(0.031, len(rows) - 0.6, "MDE ≈ 0.03 / SD", color=RED, fontsize=9.5)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 0.145)
    ax.set_xlabel("β（单局胜率增益 / win-probability gain per SD）")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, "metric_resource_value.svg")


def main() -> None:
    games = pd.read_parquet(ROOT / "data/processed/games.parquet")
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    figure_1_volume(games)
    figure_2_scale()
    figure_3_loto()
    figure_4_ceiling()
    figure_5_quality(heroes, games)
    figure_6_auc()
    figure_7_top13()
    figure_8_forest()
    figure_9_value_gate_power()
    figure_10_search_results()
    figure_11_ope()
    figure_12_calibration()
    figure_13_resource_value()


if __name__ == "__main__":
    main()
