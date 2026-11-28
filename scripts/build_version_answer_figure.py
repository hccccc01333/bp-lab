"""Figure: version-answer signal collapses when coverage expands 16->56 heroes.

Single publication-style figure with two panels:
  (a) controlled logistic coefficient + placebo p, small vs large coverage
  (b) ban_val quartile win rate, small vs large coverage

Usage: python scripts/build_version_answer_figure.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUT = ROOT / "docs/figures/version_answer_coverage.png"
OUT.parent.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 10,
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.size": 4, "ytick.major.width": 0.8, "legend.frameon": False,
})
BLUE, RED, GREY = "#3b6fb6", "#c0392b", "#9aa5b1"

small = json.loads((REPORTS / "version_answer_validation.json").read_text(encoding="utf-8"))
full = json.loads((REPORTS / "version_answer_full.json").read_text(encoding="utf-8"))

sc = small["Q1_ban_controlled"]["coef"]; sp = small["Q1_ban_controlled"]["p"]
fc = full["controlled_ban"]["coef"]; fp = full["controlled_ban"]["p"]
spl = small["Q4_placebo"]["placebo_p"]; fpl = full["placebo"]["p"]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

# panel a: coefficient and placebo p
ax = axes[0]
x = np.arange(2)
coefs = [sc, fc]
ax.bar(x, coefs, color=[BLUE, RED], alpha=0.85, width=0.5)
for i, (c, p, pl) in enumerate([(sc, sp, spl), (fc, fp, fpl)]):
    ax.text(i, c + 0.03, f"coef={c:.2f}\np={p:.3f}", ha="center", fontsize=8.5)
    ax.text(i, -0.18, f"placebo p={pl:.3f}", ha="center", fontsize=8.5,
            color=GREY if pl > 0.05 else RED)
ax.axhline(0, color="#34495e", lw=1)
ax.set_xticks(x); ax.set_xticklabels(["Top 16 英雄\n(仅全部分路)", "扩大到 56 英雄\n(全部 position 分段)"])
ax.set_ylabel("控制 Elo + 蓝方后的 logistic 系数\nControlled coefficient")
ax.set_title("(a) 信号随覆盖扩大而消失", loc="left", fontsize=10.5)
ax.set_ylim(-0.3, max(coefs) * 1.5)
ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)

# panel b: quartile win rate
ax = axes[1]
qs = np.arange(1, 5)
sq = [r["win"] for r in small["Q5_ban_quartile"]]
fq = [r["win"] for r in full["quartiles"]]
ax.plot(qs, sq, "o-", color=BLUE, lw=2, label="Top 16 英雄")
ax.plot(qs, fq, "s-", color=RED, lw=2, label="扩大到 56 英雄")
ax.axhline(0.5, color=GREY, ls="--", lw=1)
ax.set_xticks(qs); ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4"])
ax.set_xlabel("ban_val 四分位（低 → 高）\nban_val quartile")
ax.set_ylabel("该组胜率\nWin rate")
ax.set_ylim(0.42, 0.60)
ax.legend(loc="lower right")
ax.set_title("(b) 单调趋势在扩大覆盖后消失", loc="left", fontsize=10.5)
ax.grid(axis="y", color="#e8ecf1", lw=0.7, zorder=0); ax.set_axisbelow(True)

fig.suptitle("版本答案假设：小样本显著是选择效应，扩大覆盖后信号消失\n"
             "Version-answer signal collapses when hero coverage expands 16→56",
             fontsize=12, y=0.99)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT, dpi=180, bbox_inches="tight")
print(f"[fig] wrote {OUT}")
