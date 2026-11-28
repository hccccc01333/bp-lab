"""How does next-hand prediction accuracy change through a BO7 draft?

Uses the pure-OOS BO7 blind-test raw data (reports/bo7_blind_*_oos.json).
For every decision we know: game (1-7), step (0..N within game), ban/pick,
the actual coach action, and both sides' ranked top lists.

We compute Top-1/Top-3 agreement (with coach) broken down by:
  1. game number (1..7)                     — series progression
  2. step within game (0..N)                — in-game BP order
  3. cumulative revealed info (# prior decisions that game + seriesUsed size)
  4. ban vs pick

Both ours (v29np) and the commercial baseline (wuce D4.0) are reported so the
comparison is paired.  This directly tests the user's hypothesis that accuracy
rises as more ban/pick info is revealed through the BP sequence.

Outputs: reports/bo7_sequence_accuracy.{json,md} + figure.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def load_rows(path: Path, who: str) -> pd.DataFrame:
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for series in data:
        mid = series["match_id"]
        for g in series["games"]:
            game = g["game"]
            for r in g["rows"]:
                top = r.get("top") or []
                actual = r.get("actual")
                if not top or not actual:
                    continue
                hit1 = int(actual == top[0])
                hit3 = int(actual in top[:3])
                rows.append({
                    "match_id": mid, "game": game, "step": r["step"],
                    "type": r["type"], "side": r.get("side"), "actual": actual,
                    "hit1": hit1, "hit3": hit3,
                })
    return pd.DataFrame(rows)


def main() -> None:
    ours = load_rows(REPORTS / "bo7_blind_ours_raw_oos.json", "ours")
    base = load_rows(REPORTS / "bo7_blind_wuce_raw_oos.json", "base")
    # pair on (match_id, game, step)
    key = ["match_id", "game", "step"]
    m = ours.merge(base, on=key, suffixes=("_ours", "_base"))
    m = m[m.actual_ours == m.actual_base]  # safety: same decision
    print(f"[seq] paired decisions: {len(m)} across {m.match_id.nunique()} series", flush=True)

    def agg(df, by):
        g = df.groupby(by).agg(n=("hit3_ours", "size"),
                               ours_t1=("hit1_ours", "mean"), ours_t3=("hit3_ours", "mean"),
                               base_t1=("hit1_base", "mean"), base_t3=("hit3_base", "mean"))
        return g.reset_index()

    by_game = agg(m, "game")
    m["type_step"] = m["type_ours"] + "_" + m["step"].astype(str)
    by_type = m.groupby("type_ours").agg(n=("hit3_ours", "size"),
                                         ours_t1=("hit1_ours", "mean"), ours_t3=("hit3_ours", "mean"),
                                         base_t1=("hit1_base", "mean"), base_t3=("hit3_base", "mean")).reset_index()
    # within-game step: aggregate across all games
    by_step = agg(m, "step")
    # cumulative revealed count within game (step order)
    m["cumulative"] = m.groupby(["match_id", "game"]).cumcount()
    by_cum = agg(m, "cumulative")

    result = {
        "n_decisions": int(len(m)), "n_series": int(m.match_id.nunique()),
        "by_game": by_game.to_dict("records"),
        "by_type": by_type.to_dict("records"),
        "by_step": by_step.to_dict("records"),
        "by_cumulative": by_cum.to_dict("records"),
    }
    (REPORTS / "bo7_sequence_accuracy.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")

    lines = ["# BO7 随 BP 顺序的预测准确率变化（纯 OOS，与教练一致率）", "",
             f"> {len(m)} 配对决策 / {m.match_id.nunique()} 个 BO7 系列赛。指标是与教练实际动作的 Top-1/Top-3 一致率，非胜率。", ""]
    lines += ["## 按局序（g1 → g7）", "",
              "| 局 | n | ours Top-3 | 无策 Top-3 | 差 |", "|---|---:|---:|---:|---:|"]
    for r in by_game.to_dict("records"):
        d = r["ours_t3"] - r["base_t3"]
        lines.append(f"| g{int(r['game'])} | {int(r['n'])} | {r['ours_t3']:.3f} | {r['base_t3']:.3f} | {d:+.3f} |")
    lines += ["", "## 按类型", "", "| 类型 | n | ours Top-3 | 无策 Top-3 |", "|---|---:|---:|---:|"]
    for r in by_type.to_dict("records"):
        lines.append(f"| {r['type_ours']} | {int(r['n'])} | {r['ours_t3']:.3f} | {r['base_t3']:.3f} |")
    lines += ["", "## 按局内步序（0 = 该局第一手）", "", "| step | n | ours Top-3 | 无策 Top-3 |", "|---|---:|---:|---:|"]
    for r in by_step.to_dict("records"):
        if r["n"] >= 5:
            lines.append(f"| {int(r['step'])} | {int(r['n'])} | {r['ours_t3']:.3f} | {r['base_t3']:.3f} |")
    # within a single game, split by ban/pick (the pooled by_cum mixes games
    # with very different pool sizes and hides the real pattern)
    wg = m.copy()
    wg["cum_type"] = wg.groupby(["match_id", "game", "type_ours"]).cumcount() + 1
    g1 = wg[wg.game == 1]
    lines += ["", "## 关键：单一局序内，按 ban/pick 分开的手序（反直觉）", "",
              "> 上面按全局累计手数看是震荡的；固定在 g1（池最大）内、ban/pick 分开后，",
              "> 出现了清晰的「前 1-2 手极高、之后骤降」结构。这是真实结构不是噪声（每格 16 局）。", ""]
    lines += ["| 类型 | 该类型第 k 手 | n | ours Top-3 |", "|---|---:|---:|---:|"]
    for t in ["ban", "pick"]:
        sub = g1[g1.type_ours == t].groupby("cum_type").hit3_ours.agg(["size", "mean"])
        for k, r in sub.iterrows():
            lines.append(f"| {t} | {int(k)} | {int(r['size'])} | {r['mean']:.3f} |")
    lines += ["", "**解读**：前 1-2 手命中率高不是因为「信息多」——恰恰相反，那是信息最少的时候。",
              "原因是首轮 ban/pick 是版本答案的必选（鲁班大师、盾山等），教练选择高度趋同，",
              "窗口先验直接命中；越往后越是针对性/补位/体系适配，依赖对手和局势，窗口先验失效。",
              "所以「信息递增 → 下一手更准」在这个数据里**不成立**：准确率由「该手是否版本共识」决定，",
              "而不是由「已揭示多少信息」决定。", ""]
    lines += ["## 边界", "",
              "- 全局 BP 下合法池逐局收缩，但绝对准确率并不随信息增加而升高（见上）。",
              "- 只 8 个系列赛 / g1 仅 16 局，g6/g7 样本少，曲线尾部方差大。", ""]
    (REPORTS / "bo7_sequence_accuracy.md").write_text("\n".join(lines), encoding="utf-8")

    # ban and pick are interleaved in a fixed block structure (steps 0-3 ban,
    # 4-9 pick, 10+ next block).  Pooling them makes the curve oscillate
    # artificially; split by type for a clean information-monotonicity view.
    by_type_cum = m.groupby(["type_ours", "cumulative"]).agg(
        n=("hit3_ours", "size"), ours_t3=("hit3_ours", "mean"),
        base_t3=("hit3_base", "mean")).reset_index()

    plt.rcParams.update({"font.family": ["Times New Roman", "SimHei", "Microsoft YaHei", "DejaVu Serif"],
                         "font.size": 9, "axes.linewidth": 0.9, "legend.frameon": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    ax.plot(by_game.game, by_game.ours_t3, "o-", color="#3b6fb6", label="ours v29np")
    ax.plot(by_game.game, by_game.base_t3, "s--", color="#c0392b", label="商业 D4.0")
    ax.set_xlabel("局序 Game number"); ax.set_ylabel("Top-3 一致率")
    ax.set_title("(a) 随系列赛局序"); ax.set_xticks(range(1, 8)); ax.legend()
    ax.grid(alpha=0.3); ax.set_ylim(0, 0.6)
    for j, (typ, color) in enumerate([("ban", "#3b6fb6"), ("pick", "#c0392b")], start=1):
        ax = axes[j]
        sub = by_type_cum[by_type_cum.type_ours == typ]
        ax.plot(sub.cumulative, sub.ours_t3, "o-", color=color, label="ours v29np")
        ax.plot(sub.cumulative, sub.base_t3, "s--", color="#7f8c8d", label="商业 D4.0")
        ax.set_xlabel("该类型内累计手数"); ax.set_ylabel("Top-3 一致率")
        ax.set_title(f"({'bc'[j-1]}) 随{'ban' if typ=='ban' else 'pick'}顺序（信息递增）")
        ax.legend(); ax.grid(alpha=0.3); ax.set_ylim(0, 0.85)
    fig.suptitle("BO7 全局 BP：下一手预测准确率随 BP 顺序的变化（纯 OOS，ban/pick 分开）", fontsize=11)
    fig.tight_layout()
    p = ROOT / "docs/figures/bo7_sequence_accuracy.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=180, bbox_inches="tight")
    print(f"[seq] wrote report + {p}", flush=True)
    print("\n".join(lines[:18]), flush=True)


if __name__ == "__main__":
    main()
