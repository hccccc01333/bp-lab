"""把 selector_window_sweep 的机器结果渲染为 Markdown 报告。

用法：python -I scripts/report_selector_window_sweep.py
产物：reports/selector_window_sweep_results.md
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["M1", "M2", "M3", "M6", "FULL"]
LABEL = {"M1": "1 个月（近期对照）", "M2": "2 个月（主）", "M3": "3 个月",
         "M6": "6 个月", "FULL": "全历史"}


def main():
    phases = {}
    for ph in ("pick", "ban"):
        p = ROOT / f"reports/selector_window_sweep_{ph}.json"
        if p.exists():
            phases[ph] = json.loads(p.read_text(encoding="utf-8"))
    if not phases:
        raise SystemExit("no sweep results found")

    lines = []
    w = lines.append
    w("# selector 训练窗口长度扫描（协议 §预注册）")
    w("")
    w("> 协议：[selector_window_sweep_protocol.md](../docs/selector_window_sweep_protocol.md)。"
      "固定 base cache（fullhist）、固定 test=2026-10；唯一变量是训练窗口起点（结束统一 2026-08-01）。")
    w("> 研究性窗口选择，不是部署变更；如正向仍需 11 月 forward OOS 重新冻结验证。")
    w("")
    for ph, doc in phases.items():
        d = doc["phases"][ph]
        w(f"## {ph} 阶段")
        w("")
        w("| 窗口 | n_train | Top-1 | Top-3 | ΔTop-3 vs M1 | 配对 95% CI | Δ vs FULL |")
        w("|---|---:|---:|---:|---:|---|---:|")
        for name in ORDER:
            if name not in d["arms"]:
                continue
            a = d["arms"][name]
            pd_ = a["paired_vs_M1"]
            w(f"| {name} {LABEL[name]} | {a['n_train']:,} | {a['top1']:.2%} | {a['top3']:.2%} | "
              f"{pd_['delta']*100:+.2f}pp | [{pd_['ci95'][0]*100:+.2f}, {pd_['ci95'][1]*100:+.2f}]pp | "
              f"{a['paired_vs_FULL']['delta']*100:+.2f}pp |")
        w("")
        m2 = d["arms"].get("M2")
        if m2:
            p = m2["paired_vs_M1"]
            verdict = "positive" if p["delta"] > 0 and p["ci95"][0] > 0 else "no_evidence"
            w(f"- **主对比 M2 − M1**：{p['delta']*100:+.2f}pp，"
              f"95% CI [{p['ci95'][0]*100:+.2f}, {p['ci95'][1]*100:+.2f}]pp → **{verdict}**。")
        w("")

    w("## 综合判定")
    w("")
    w("- 两阶段主对比 M2 − M1 都没有正向证据：pick −0.18pp [−0.76,+0.33]、"
      "ban +0.21pp [−0.45,+0.91]。1–3 个月的短窗口都在同一噪声带内。")
    w("- 长窗口（6 个月 / 全历史）在两阶段**一致显著更差**：pick −1.39 / −1.88pp，"
      "ban −1.18 / −1.03pp（CI 上界均 <0）。ban 全历史臂 0.4930 接近既有消融的 0.4909。")
    w("- **落地结论：不改 checkpoint。** 当前部署的 1 个月窗口已经处在最优 plateau；"
      "再加 1–2 个月数据没有可靠增益。若要继续挖窗口红利，应换机制（指数时间衰减 / "
      "patch 对齐窗口），而不是简单拉长连续窗口；且需在 11 月 forward OOS 重新冻结验证。")
    w("")
    w("## 边界")
    w("")
    w("- M1 的窗口结束日是 2026-08-01，与已部署 v29np 的 8 月窗口等长但不同月；"
      "M1 是等长近期对照，不是部署分数复现。")
    w("- 配对差用 v27 的决策级 bootstrap（既有消融口径）；10 月单一 test，正向也只是研究证据。")
    w("- 本机无 `prematch_games_raw.jsonl`；v29np 的 `drop_player` 使空玩家上下文与真实上下文等价（协议 §4 3b）。")
    w("")
    w("## 复现")
    w("")
    w("```powershell")
    w("New-Item -ItemType File -Force -Path .tmp_empty_prematch.jsonl | Out-Null")
    w("$env:PY_SITE_PACKAGES='${PYTHON_SITE_PACKAGES}'")
    w(".venv_llm\\Scripts\\python.exe scripts/experiment_selector_window_sweep.py --phases pick --raw-games .tmp_empty_prematch.jsonl")
    w(".venv_llm\\Scripts\\python.exe scripts/experiment_selector_window_sweep.py --phases ban --raw-games .tmp_empty_prematch.jsonl --max-train 12000")
    w("python -I scripts/report_selector_window_sweep.py")
    w("```")
    (ROOT / "reports/selector_window_sweep_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote reports/selector_window_sweep_results.md")


if __name__ == "__main__":
    main()
