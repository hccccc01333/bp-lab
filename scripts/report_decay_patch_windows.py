"""渲染指数衰减 / patch 对齐窗口结果为 Markdown。

用法：python -I scripts/report_decay_patch_windows.py
产物：reports/decay_patch_windows_results.md
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["M1", "M2", "E14", "E30", "E60", "P2", "P3"]
LABEL = {
    "M1": "硬截断 1 月（基线）", "M2": "硬截断 2 月",
    "E14": "指数衰减 HL=14d", "E30": "指数衰减 HL=30d（主1）", "E60": "指数衰减 HL=60d",
    "P2": "patch 对齐 06-25（主2）", "P3": "patch 对齐 04-29",
}


def main():
    d = json.loads((ROOT / "reports/decay_patch_windows_results.json").read_text(encoding="utf-8"))
    lines = []
    w = lines.append
    w("# 指数时间衰减 / patch 对齐窗口（pick 阶段）")
    w("")
    w("> 协议：[decay_patch_window_protocol.md](../docs/decay_patch_window_protocol.md)（运行前写定）。"
      "固定 base cache 与 test=2026-10，v29np，2 seeds 集成；只改训练样本权重或起止日。")
    w("")
    w("| 臂 | n_train | Top-1 | Top-3 | Δ vs M1 | 95% CI |")
    w("|---|---:|---:|---:|---:|---|")
    for name in ORDER:
        r = d["results"][name]
        p = r["paired_vs_M1"]
        w(f"| {name} {LABEL[name]} | {r['n_train']:,} | {r['top1']:.2%} | {r['top3']:.2%} | "
          f"{p['delta']*100:+.2f}pp | [{p['ci95'][0]*100:+.2f}, {p['ci95'][1]*100:+.2f}]pp |")
    w("")
    for name in ("E30", "P2"):
        r = d["results"][name]
        p = r["paired_vs_M1"]
        w(f"- **主对比 {name} − M1**：{p['delta']*100:+.2f}pp，"
          f"95% CI [{p['ci95'][0]*100:+.2f}, {p['ci95'][1]*100:+.2f}]pp → "
          f"**{d['verdict'][name]}**。")
    w("")
    w("## 判定")
    w("")
    w("- 指数衰减三档（HL=14/30/60 天）的 Top-3 全部**低于**硬截断 1 个月窗口："
      "43.82% / 43.73% / 43.52% vs 44.97%，三档 CI 上界均 <0（显著更差）。"
      "全历史加权虽然压低了旧样本，但没被完全排除的旧样本仍稀释了近期分布；硬截断更干净。")
    w("- patch 对齐（06-25 起，约 37 天）44.76% 与硬截断 M1 44.97% 无差异，"
      "另一个边界 P3 44.15% 也低于 M1 → **版本日切窗不是增益来源**。")
    w("- 两项主对比均无正向证据；**不改 checkpoint**。窗口红利在「硬截断 + 短窗口」"
      "这一档已经吃完，继续做权重/对齐工程没有收益。")
    w("")
    w("## 复现")
    w("")
    w("```bash")
    w(".venv_llm\\Scripts\\python.exe scripts/experiment_decay_patch_windows.py")
    w("python -I scripts/report_decay_patch_windows.py")
    w("```")
    (ROOT / "reports/decay_patch_windows_results.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote reports/decay_patch_windows_results.md")


if __name__ == "__main__":
    main()
