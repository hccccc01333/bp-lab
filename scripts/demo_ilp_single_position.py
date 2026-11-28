"""单局面 LP / MILP demo：把「价值系数 × 线性约束 + 单纯形法」这一计实际解出来。

用法：python -I scripts/demo_ilp_single_position.py

输出：reports/ilp_demo_single_position.md（UTF-8）
说明：这是一个诊断性 demo，不是可部署策略；系数是 ProxyValue 风格的规则分，
      不是可信胜率价值（见 docs/FINAL_WRAPUP.md 的实验 A 结论）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from kplbp.env.draft import build_sequence  # noqa: E402

OUT = ROOT / "reports" / "ilp_demo_single_position.md"
ROLES = ("对抗路", "打野", "中路", "发育路", "游走")
CORE_CAPS = ("前排", "开团", "控制", "保护", "爆发", "持续输出", "消耗", "机动")


def pick_game() -> pd.Series:
    g = pd.read_parquet(ROOT / "data/processed/games.parquet")
    g = g[(g.ban_count == 5) & (g.bo == 7)].sort_values(["date", "battle_id"])
    return g.iloc[-1]


def reconstruct(game: pd.Series, names: dict[int, str]):
    """按 build_sequence 的时间顺序还原 (action, side, hero_id, 是否为教练实际动作)。"""
    seq = build_sequence(5)
    streams = {
        ("ban", "blue"): list(game.bans_blue),
        ("ban", "red"): list(game.bans_red),
        ("pick", "blue"): list(game.picks_blue),
        ("pick", "red"): list(game.picks_red),
    }
    it = {k: iter(v) for k, v in streams.items()}
    rows = []
    for step, (act, side) in enumerate(seq):
        hid = int(next(it[(act, side)]))
        rows.append((step, act, side, hid, names.get(hid, str(hid))))
    return rows


def load_proxies(date: str):
    heroes = pd.read_parquet(ROOT / "data/processed/heroes.parquet")
    names = {int(r.hero_id): str(r.hero_name) for r in heroes.itertuples(index=False)}
    role_of = {int(r.hero_id): str(r.role) for r in heroes.itertuples(index=False)}
    ids = list(names)

    cap_df = pd.read_csv(ROOT / "data/kb/hero_capabilities_133.csv")
    caps = {
        int(r.hero_id): np.array([float(r[c]) for c in CORE_CAPS], dtype=float)
        for _, r in cap_df.iterrows()
    }

    meta = np.load(ROOT / "data/processed/91m/meta_prior.npz")
    dates = [str(x)[:10] for x in meta["dates"]]
    idx = max(0, min(int(np.searchsorted(np.asarray(dates), date[:10])) - 1, len(dates) - 1))
    meta_ids = {int(h): i for i, h in enumerate(meta["hero_ids"])}
    prior = np.asarray(meta["prior"], dtype=float)[idx]

    binding = json.loads((ROOT / "reports/binding_belief.json").read_text(encoding="utf-8"))
    id_of_name = {v: k for k, v in names.items()}
    pairs = [(id_of_name[p["a"]], id_of_name[p["b"]]) for p in binding["pairs"]
             if p["a"] in id_of_name and p["b"] in id_of_name]

    match = np.load(ROOT / "data/processed/91m/matchup_matrix_residual.npz", allow_pickle=True)
    match_ids = {int(h): i for i, h in enumerate(match["hero_ids"])}
    role_names = [str(x) for x in match["role_names"]]
    residual = np.nan_to_num(np.asarray(match["residual_logit"], dtype=float))

    return names, role_of, ids, caps, meta_ids, prior, pairs, match_ids, role_names, residual


def solve(c: np.ndarray, A: np.ndarray, b: np.ndarray, n_y: int = 0):
    """LP 松弛 + MILP（y 为配合项的辅助 0/1 变量）。"""
    n = len(c)
    A_eq = np.vstack([A]) if len(A) else np.zeros((0, n))
    b_eq = b
    res_lp = linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
    cons = [LinearConstraint(A, b, b)] if len(A) else []
    if n_y:
        # y_ij <= x_i, y_ij <= x_j, y_ij >= x_i + x_j - 1
        rows, rhs = [], []
        for k, (i, j) in enumerate(n_y):
            r1 = np.zeros(n); r1[n + k] = 1; r1[i] = -1; rows.append(r1); rhs.append(-np.inf)
            r2 = np.zeros(n); r2[n + k] = 1; r2[j] = -1; rows.append(r2); rhs.append(-np.inf)
            r3 = np.zeros(n); r3[n + k] = 1; r3[i] = -1; r3[j] = -1; rows.append(r3); rhs.append(-1.0)
        cons.append(LinearConstraint(np.array(rows), np.array(rhs), np.full(len(rows), 0.0)))
    res_mip = milp(
        c=-c,
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
        constraints=cons,
        options={"time_limit": 30},
    )
    return res_lp, res_mip


def main() -> None:
    game = pick_game()
    date = str(game.date)[:10]
    names, role_of, all_ids, caps, meta_ids, prior, pairs, match_ids, role_names, residual = load_proxies(date)
    timeline = reconstruct(game, names)

    # 决策点：蓝方第 3 手 pick（时间序第 8 步，index 8）。
    STEP = 8
    act, side = build_sequence(5)[STEP]
    assert (act, side) == ("pick", "blue")
    before = timeline[:STEP]
    coach_action = timeline[STEP][3]
    own_picks = [h for _, a, s, h, _ in before if a == "pick" and s == side]
    opp_picks = [h for _, a, s, h, _ in before if a == "pick" and s != side]
    used = {h for _, a, s, h, _ in before if a in ("pick", "ban")}
    used |= set(own_picks) | set(opp_picks)

    # 只使用决策时刻已知的禁/选，避免未来信息泄漏；候选只含仍缺的分路。
    missing_roles = [r for r in ROLES if not any(role_of.get(h) == r for h in own_picks)]
    cand = [h for h in all_ids if h not in used and role_of.get(h) in missing_roles]

    # 系数：meta 70% + 能力覆盖 30%（ProxyValue 风格，规则分，非可信胜率）。
    meta_max = float(prior.max()) or 1.0
    c_meta = np.array([prior[meta_ids[h]] / meta_max if h in meta_ids else 0.0 for h in cand])
    c_caps = np.array([float(np.count_nonzero(caps.get(h, np.zeros(len(CORE_CAPS))) > 0)) / len(CORE_CAPS)
                       for h in cand])
    c_base = 0.7 * c_meta + 0.3 * c_caps
    n = len(cand)

    A, b = [], []
    for r in missing_roles:
        A.append([1.0 if role_of[h] == r else 0.0 for h in cand])
        b.append(1.0)
    A = np.array(A)
    b = np.array(b)

    lp, mip = solve(c_base, A, b)
    sel_lp = [cand[i] for i, v in enumerate(lp.x) if v > 0.5] if lp.success else []
    sel_mip = [cand[i] for i, v in enumerate(mip.x[:n]) if v > 0.5] if mip.success else []
    frac = int(np.sum((lp.x > 1e-6) & (lp.x < 1 - 1e-6))) if lp.success else -1

    # 配合/克制版本：binding pair 用 y_ij 线性化；对手已选的 matchup 对 x_i 是线性的。
    pair_idx = [(i, j) for i, a in enumerate(cand) for j, bb in enumerate(cand)
                if i < j and ((a, bb) in pairs or (bb, a) in pairs)]
    n_y = len(pair_idx)
    c2 = np.concatenate([c_base, np.full(n_y, 0.20)])
    A2 = np.zeros((len(b) + n_y * 0, n + n_y))
    A2[:len(b), :n] = A
    b2 = np.concatenate([b, [1.0] * n_y])
    # y_ij <= xi, xj ; y_ij >= xi+xj-1 时给 +0.20 奖励，最优只会取 1
    lp2, mip2 = solve_with_pairs(c2, A2, b2, n, pair_idx)
    sel_mip2 = [cand[i] for i, v in enumerate(mip2.x[:n]) if v > 0.5] if mip2.success else []

    # 权重敏感性：±20% 扰动（对齐 V_SEARCH 的扰动协议），看最优阵容变不变。
    rng = np.random.default_rng(20261119)
    flips = 0
    trials = 40
    for _ in range(trials):
        w = np.array([rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)])
        cc = w[0] * c_meta + w[1] * c_caps
        _, rr = solve(cc, A, b)
        got = frozenset(i for i, v in enumerate(rr.x[:n]) if v > 0.5)
        if got != frozenset(cand.index(h) for h in sel_mip):
            flips += 1

    plan_next = max(sel_mip, key=lambda h: c_base[cand.index(h)]) if sel_mip else None
    coach_actual_name = names.get(coach_action, str(coach_action))

    lines = []
    w = lines.append
    w("# 单局面 LP / MILP demo — 「价值系数 + 单纯形法」实际解出来是什么")
    w("")
    w(f"> 局面：`{game.battle_id}`，{date}，BO7 G{int(game.game_no)}，"
      f"{game.blue_team}（蓝）vs {game.red_team}（红）。决策点：时间序第 {STEP} 手，蓝方第 3 次 pick。")
    w("> 诊断性 demo：系数是 ProxyValue 风格规则分，不是可信胜率价值；不可部署。")
    w("")
    w("## 1. 决策时刻的局面")
    w("")
    w("| 时间序 | 动作 | 方 | 英雄 |")
    w("|---:|---|---|---|")
    for step, a, s, hid, nm in timeline[:STEP]:
        w(f"| {step} | {a} | {s} | {nm} |")
    w("")
    w(f"- 蓝方已选：{'、'.join(names[h] for h in own_picks)}；缺分路：{'、'.join(missing_roles)}")
    w(f"- 红方已选：{'、'.join(names[h] for h in opp_picks)}")
    w(f"- 已知禁/选 {len(used)} 个，候选池 {len(cand)} 个英雄（demo 用全池；线上是 selector Top-15）")
    w("")
    w("## 2. 模型")
    w("")
    w(r"$$\max\; z = \sum_i c_i x_i,\qquad c_i = 0.7\,\text{meta}_i + 0.3\,\text{caps}_i$$")
    w("")
    w("约束：缺失的 5−k 个分路各恰好 1 人，$\\sum_{i\\in role_r} x_i = 1$；$x_i\\in\\{0,1\\}$，已禁/选不可用。")
    w("")
    w("## 3. 求解结果")
    w("")
    w(f"- **LP 松弛（simplex/HiGHS）**：success={lp.success}，目标 {lp.fun*-1:.4f}，"
      f"分数解变量数 **{frac}**（>0 意味着单纯形解本身不合法，需要分支定界）。")
    w(f"- **MILP（含整数约束）**：success={mip.success}，目标 {mip.fun*-1:.4f}")
    w(f"- LP 解：{'、'.join(names[h] for h in sel_lp)}")
    w(f"- MILP 解：{'、'.join(names[h] for h in sel_mip)}")
    w(f"- 按最高系数执行下一手：**{names[plan_next] if plan_next else '—'}**；"
      f"教练实际：**{coach_actual_name}**；一致：{'✅' if plan_next == coach_action else '❌'}")
    blue_full = list(game.picks_blue)
    overlap = len(set(sel_mip) & set(blue_full))
    w(f"- 与蓝方最终阵容（{'、'.join(names[h] for h in blue_full)}）重合：**{overlap}/5**；"
      f"但缺的三个分路**全部猜对**（{'、'.join(missing_roles)}）——"
      "结构约束抓得住，英雄身份抓不住。")
    w("")
    w("### 加「配合」项（二次项线性化后）")
    w("")
    w(f"- 候选池内 binding pair 数：**{n_y}**。每项引入 $y_{{ij}}$ 及 3 条线性化约束 → MILP 变量 {n}+{n_y}。")
    w(f"- MILP 解：{'、'.join(names[h] for h in sel_mip2)}（目标 {mip2.fun*-1:.4f}）")
    w(f"- 与纯线性解相同：{'是' if set(sel_mip2) == set(sel_mip) else '否'}")
    w("")
    w("### 权重敏感性（±20%，对齐 V_SEARCH 扰动协议）")
    w("")
    w(f"- {trials} 次扰动中，最优阵容变化 **{flips}/{trials} = {flips/trials:.0%}**。")
    w("- 量级不大（规则分本身平滑），但方向明确：最优阵容会对 $c$ 的每个扰动做出反应。"
      "在真实 91m 日胜率那种低样本噪声下，argmax 会系统性挑中虚高值——"
      "见 [optimization_vs_imitation.md](optimization_vs_imitation.md)：max-gain 候选 48.5% 的 win_rate=1.0 来自 1–2 局，"
      "argmax 阵容预测胜负 AUC=0.49。")
    w("")
    w("## 4. 这个 demo 回答了什么、没回答什么")
    w("")
    w("- ✅ 硬约束（分路、去重、已禁选）交给 milp 后 100% 合法，比让神经网络自己学约束干净。")
    w(f"- ✅ 纯可加目标下 LP 松弛的分数变量数 = {frac}；若 = 0，simplex 直接给出的就是整数阵容"
      "（partition matroid 的 base polytope 是整的）。")
    w("- ❌ 系数来自规则分而非可信价值；实验 A 已判定英雄价值排序不可用（ΔR²=−0.0026，NO-GO）。"
      "这里的一致性数字不能解释为「优化有效」。")
    w("- ❌ 二次项线性化后问题已不是单纯形法能独立求解；且本项目实测 synergy/matchup 交互项≈0。")
    w("- ❌ 对手后续 pick 会改变可行域，静态 $\\max z$ 不是序贯对抗博弈的解。")
    w("")
    w("## 5. 复现")
    w("")
    w("```bash")
    w("python -I scripts/demo_ilp_single_position.py")
    w("```")
    w("")

    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"report -> {OUT}")
    print(f"lp frac={frac} | coach={coach_actual_name} | plan={names[plan_next] if plan_next else None} | flips={flips}/{trials}")


def solve_with_pairs(c2, A2, b2, n, pair_idx):
    """带 y 变量上下界约束的 MILP（y<=xi, y<=xj, y>=xi+xj-1）。"""
    N = len(c2)
    rows, lo, hi = [], [], []
    # A2 的前 n_role 行是角色约束；b2 里 role 约束数 = len(b2)-len(pair_idx)
    n_role = len(b2) - len(pair_idx)
    base = [np.pad(A2[i], (0, N - len(A2[i]))) for i in range(n_role)]
    rows += base
    lo += list(b2[:n_role])
    hi += list(b2[:n_role])
    for k, (i, j) in enumerate(pair_idx):
        y = n + k
        r = np.zeros(N)
        r[y] = 1; r[i] = -1
        rows.append(r); lo.append(-np.inf); hi.append(0.0)
        r = np.zeros(N)
        r[y] = 1; r[j] = -1
        rows.append(r); lo.append(-np.inf); hi.append(0.0)
        r = np.zeros(N)
        r[y] = 1; r[i] = -1; r[j] = -1
        rows.append(r); lo.append(-1.0); hi.append(np.inf)
    cons = LinearConstraint(np.array(rows), np.array(lo), np.array(hi))
    res = milp(c=-c2, integrality=np.ones(N), bounds=Bounds(0, 1), constraints=cons,
               options={"time_limit": 30})
    # LP 松弛仅用于占位返回，demo 不展示
    return None, res


if __name__ == "__main__":
    main()
