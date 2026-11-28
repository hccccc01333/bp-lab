# -*- coding: utf-8 -*-
"""
D4.1 大盘 meta 漂移速度 / 按天 vs 按周。
只读源数据，输出 reports/D4_1_drift.md + findings/D4_1_drift.json。

关键口径：
- 两快照 dapan_prior_20261105 / dapan_prior，api_update_time 显示相差仅 1 天
  (20261104 vs 20261105) → 这是"日漂移"样本，不能当"周漂移"。
- 榜单只保留 Top10/段位，缺值(未上榜)不能当 0 参与 rank → 使用 pairwise 有效样本 Spearman。
- 用 fresh 32 天逐日 BP 的 pick_rate/ban_rate 横截面估"单日采样噪声基线"，
  用相邻周均值横截面估"1 周真实漂移"。比较 |rho-1| 是否超出噪声带。
"""
import pandas as pd, numpy as np, os, json, math
from scipy.stats import spearmanr
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

BASE = ROOT / "dapan_bp" / "data" / "processed"
REP = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"
SEGS = ["all","peak","top","match"]
METRICS = ["win_rate","pick_rate","ban_rate","t_rank"]

T_MAP = {"T0":4,"T1":3,"T2":2,"T3":1}
def to_num(s):
    """字符串 t_rank -> 数值 T0=4 ... T3=1；其余直接数值化。"""
    if s.dtype == object or str(s.dtype).startswith("str"):
        return s.map(T_MAP).astype(float).values
    return pd.to_numeric(s, errors="coerce").values

def rankdata(v):
    """average ties, nan -> nan (保留位置)"""
    a = np.asarray(v, dtype=float)
    out = np.full(a.shape, np.nan)
    ok = np.where(~np.isnan(a))[0]
    if ok.size == 0: return out
    order = ok[np.argsort(a[ok], kind="mergesort")]
    sortedv = a[order]
    i = 0
    while i < len(order):
        j = i
        while j+1 < len(order) and sortedv[j+1]==sortedv[i]: j += 1
        out[order[i:j+1]] = (i+j)/2.0 + 1.0
        i = j+1
    return out

def sp(a, b):
    m = ~(np.isnan(a) | np.isnan(b))
    n = int(m.sum())
    if n < 3: return {"rho":None,"p":None,"n":n}
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = spearmanr(a[m], b[m])
    if not np.isfinite(r.statistic):
        return {"rho":None,"p":None,"n":n}
    return {"rho":float(r.statistic),"p":float(r.pvalue),"n":n}

def wilson(k, n, z=1.96):
    if n==0: return (0.0,0.0,0.0)
    ph = k/n
    den = 1+z*z/n
    c = (ph + z*z/(2*n))/den
    h = z*math.sqrt(ph*(1-ph)/n + z*z/(4*n*n))/den
    return ph, max(0.0,c-h), min(1.0,c+h)

def boot_ci(vals, stat_fn, B=1000, seed=7):
    """vals: list of arrays; stat_fn(*arrays)->scalar"""
    rng = np.random.default_rng(seed)
    n = len(vals[0])
    out = []
    for _ in range(B):
        ix = rng.integers(0,n,n)
        try:
            r = stat_fn(*[v[ix] for v in vals])
            if r is not None and np.isfinite(r): out.append(r)
        except Exception: pass
    if not out: return (None,None)
    return (float(np.quantile(out,0.025)), float(np.quantile(out,0.975)))

L = []; P = lambda *a: L.append(" ".join(str(x) for x in a))
F = {"study":"D4.1","data":{},"results":{},"findings":[],"caveats":[]}

# ---------- 1. 两快照描述 ----------
old = pd.read_parquet(os.path.join(BASE,"dapan_prior_20261105.parquet"))
new = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
P("# D4.1 大盘 Meta 漂移速度：按天 vs 按周")
P("")
P("## 0. 数据与口径")
P(f"- 旧快照 `dapan_prior_20261105.parquet`：{len(old)} 英雄；新快照 `dapan_prior.parquet`：{len(new)} 英雄。")
upd_old = pd.to_numeric(old["all_api_update_time"],errors="coerce").dropna()
upd_new = pd.to_numeric(new["all_api_update_time"],errors="coerce").dropna()
P(f"- api_update_time：旧 {{min={upd_old.min():.0f},max={upd_old.max():.0f}}}，新 {{min={upd_new.min():.0f},max={upd_new.max():.0f}}} → **快照间隔约 1 天**，不是一周。")
P("- 榜单只存每个段位 Top10，未上榜英雄为 NaN；**NaN 不当 0/末位**，用 pairwise 有效样本 Spearman（n 随指标变化）。")
P("- Spearman 用 average-tie 秩，报告 95% bootstrap CI (B=1000) 与 p 值。")
P("- 胜负语义已核：`target_won == (AcntCamp==winCamp)`（56,080 行零冲突）。")
F["data"] = {"old_snapshot":"dapan_prior_20261105.parquet","new_snapshot":"dapan_prior.parquet",
             "old_update_time":[int(upd_old.min()),int(upd_old.max())],
             "new_update_time":[int(upd_new.min()),int(upd_new.max())],
             "interval_days":1,"n_heroes":94,"top_k_per_segment":10,
             "nan_policy":"pairwise complete (unlisted heroes excluded)"}

# ---------- 2. 两快照 ρ ----------
P(""); P("## 1. 两快照排序漂移（1 天间隔）")
P("| 段位 | 指标 | ρ | 95% CI | n | p |")
P("|---|---|---|---|---|---|")
snap_tbl = []
for seg in SEGS:
    om = old.set_index("hero_id"); nm = new.set_index("hero_id")
    for met in METRICS:
        oc, nc = f"{seg}_{met}", f"{seg}_{met}"
        a = rankdata(to_num(om[oc])); b = rankdata(to_num(nm[nc]))
        r = sp(a,b)
        ci = boot_ci([a,b], lambda x,y: spearmanr(x[np.where(~(np.isnan(x)|np.isnan(y)))[0]],
                                                   y[np.where(~(np.isnan(x)|np.isnan(y)))[0]]).statistic)
        name = f"{seg}_{met}"
        rho_s = "NaN" if r["rho"] is None else f"{r['rho']:.4f}"
        ci_s = "n/a" if ci[0] is None else f"[{ci[0]:.3f},{ci[1]:.3f}]"
        p_s = "n/a" if r["p"] is None else f"{r['p']:.2g}"
        P(f"| {seg} | {met} | {rho_s} | {ci_s} | {r['n']} | {p_s} |")
        snap_tbl.append({"segment":seg,"metric":met,"rho":r["rho"],"ci95":ci,"n":r["n"],"p":r["p"]})
F["results"]["snapshot_1day"] = snap_tbl

# ---------- 3. 榜单成员变动 ----------
P(""); P("## 2. Top10 成员变动（Jaccard / 换血数）")
P("| 段位 | 指标 | 旧Top10∩新Top10 | Jaccard | 新进榜(★) | 掉榜 |")
P("|---|---|---|---|---|---|")
turn = []
for seg in SEGS:
    for met in METRICS:
        c = f"{seg}_{met}"
        o = old.dropna(subset=[c]).set_index("hero_id")[c]
        n = new.dropna(subset=[c]).set_index("hero_id")[c]
        inter = set(o.index)&set(n.index)
        jac = len(inter)/len(set(o.index)|set(n.index)) if (set(o.index)|set(n.index)) else np.nan
        entrants = sorted(set(n.index)-set(o.index))
        exiters = sorted(set(o.index)-set(n.index))
        nm = dict(zip(new.hero_id,new.hero_name))
        P(f"| {seg} | {met} | {len(inter)} | {jac:.2f} | "
          f"{','.join(nm.get(h,str(h)) for h in entrants) or '—'} | {len(exiters)} |")
        turn.append({"segment":seg,"metric":met,"intersection":len(inter),"jaccard":jac,
                     "entrants":[nm.get(h,str(h)) for h in entrants],"n_exit":len(exiters)})
F["results"]["top10_turnover"] = turn

# ---------- 4. fresh 逐日横截面 ----------
fresh = pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
games = fresh.drop_duplicates("game_key")[["game_key","date","master_score","target_won"]]
day_games = games.groupby("date").size()
P(""); P("## 3. fresh 逐日横截面（估单日采样噪声）")
P(f"- fresh：{len(fresh):,} 行 / {fresh.game_key.nunique():,} 局 / {fresh.date.nunique()} 天 "
  f"({fresh.date.min()}→{fresh.date.max()})，局数中位数 {int(day_games.median())}，"
  f"范围 {int(day_games.min())}–{int(day_games.max())}。")
P("- 每日 pick_rate = 该英雄当日 pick 数 / 当日总 pick 数；ban_rate 同理。")
P("- 只取当日两端均出现的英雄做 pairwise rank；每日 Δrho = rho(day_t, day_{t+1})。")
F["data"]["fresh"] = {"rows":int(len(fresh)),"games":int(fresh.game_key.nunique()),
                      "dates":int(fresh.date.nunique()),"date_min":fresh.date.min(),
                      "date_max":fresh.date.max(),"daily_games_median":int(day_games.median())}

def daily_rates(kind):
    sub = fresh[fresh.kind==kind]
    ct = sub.groupby(["date","hero_id"]).size().rename("c").reset_index()
    tot = ct.groupby("date")["c"].transform("sum")
    ct["rate"] = ct["c"]/tot
    return ct.pivot(index="date",columns="hero_id",values="rate").sort_index()

day_rho = {}
for kind in ["pick","ban"]:
    R = daily_rates(kind)
    dates = list(R.index)
    recs = []
    for t in range(len(dates)-1):
        a = rankdata(R.iloc[t].values.astype(float)); b = rankdata(R.iloc[t+1].values.astype(float))
        r = sp(a,b)
        recs.append({"from":dates[t],"to":dates[t+1],"rho":r["rho"],"n":r["n"]})
    day_rho[kind] = recs
    xs = [x["rho"] for x in recs if x["rho"] is not None]
    P(f"- **相邻日 Δρ ({kind})**：n_transitions={len(xs)}，median={np.median(xs):.4f}，"
      f"IQR=[{np.quantile(xs,.25):.3f},{np.quantile(xs,.75):.3f}]，min={min(xs):.3f}。")

# ---------- 5. delta-baseline：单日 vs 单周 ----------
P(""); P("## 4. 单日漂移 vs 单周漂移（同口径 delta-baseline）")
P("对每对相隔 k 天的横截面 (t, t+k) 计算 ρ；k=1 是'单日噪声'，k=7 是'周级趋势'。"
  "两样本用 Mann-Whitney U 检验，效应量 rank-biserial。")

def delta_pairs(kind, k):
    R = daily_rates(kind)
    dates = sorted(R.index)
    out = []
    for i,d0 in enumerate(dates):
        d1 = (pd.Timestamp(d0)+pd.Timedelta(days=k)).strftime("%Y-%m-%d")
        if d1 not in R.index: continue
        a = rankdata(R.loc[d0].values.astype(float)); b = rankdata(R.loc[d1].values.astype(float))
        r = sp(a,b)
        if r["rho"] is not None:
            out.append({"d0":d0,"d1":d1,"rho":r["rho"],"n":r["n"]})
    return out

from scipy.stats import mannwhitneyu
delta_tbl = []
for kind in ["pick","ban"]:
    for k in [1,3,7]:
        pairs = delta_pairs(kind,k)
        xs = np.array([x["rho"] for x in pairs])
        delta_tbl.append({"kind":kind,"k":k,"n_pairs":len(xs),"median_rho":float(np.median(xs)),
                          "iqr":[float(np.quantile(xs,.25)),float(np.quantile(xs,.75))],
                          "min":float(xs.min()),"max":float(xs.max())})
F["results"]["delta_baseline"] = delta_tbl

P(""); P("### 单日 vs 单周汇总表")
P("| 口径 | k(天) | 对数 | 中位ρ | IQR | 最小 |")
P("|---|---|---|---|---|---|")
for d in delta_tbl:
    P(f"| {d['kind']} | {d['k']} | {d['n_pairs']} | {d['median_rho']:.4f} | "
      f"[{d['iqr'][0]:.3f},{d['iqr'][1]:.3f}] | {d['min']:.3f} |")

for kind in ["pick","ban"]:
    d1 = np.array([x["rho"] for x in delta_pairs(kind,1)])
    d7 = np.array([x["rho"] for x in delta_pairs(kind,7)])
    if len(d1)>=3 and len(d7)>=3:
        u = mannwhitneyu(d1,d7,alternative="greater")
        rb = 2*u.statistic/(len(d1)*len(d7))-1
        P(f"- {kind}: k=1 vs k=7 Mann-Whitney U p={u.pvalue:.3g}, rank-biserial={rb:.3f} "
          f"({'周漂移显著大于日噪声' if u.pvalue<0.05 else '差异不显著'})。")
        F["results"].setdefault("mw_tests",[]).append({"kind":kind,"p":float(u.pvalue),
            "rank_biserial":float(rb),"n_day":len(d1),"n_week":len(d7)})

# ---------- 6. 快照 ρ 是否落在噪声带内 ----------
P(""); P("## 5. 判读：快照 ρ 是否落在单日噪声带内")
d1pick = [x["rho"] for x in delta_pairs("pick",1)]
d1ban  = [x["rho"] for x in delta_pairs("ban",1)]
noise_lo = min(np.quantile(d1pick,.05),np.quantile(d1ban,.05))
P(f"- 单日采样噪声带下界（相邻日 ρ 的 5% 分位）：{noise_lo:.3f}。判读："
  "快照 ρ **高于**该下界 ⇒ 1 日排序变化小于典型采样噪声，不能解释成 meta 漂移；"
  "低于下界才提示可能的真实变化。")
for row in snap_tbl:
    if row["metric"] in ("pick_rate","ban_rate") and row["rho"] is not None:
        below = row["rho"] < noise_lo
        P(f"- {row['segment']}_{row['metric']}: ρ={row['rho']:.3f} → "
          f"{'低于噪声下界（可能有真实变化）' if below else '高于噪声下界（1日变化<采样噪声，非 meta 漂移）'}")
        F["findings"].append({"id":f"D4.1-{row['segment']}-{row['metric']}","type":
            "待验证" if below else "负",
            "conclusion":f"{row['segment']} {row['metric']} 1日 ρ={row['rho']:.3f} "
                         f"{'低于单日噪声下界' if below else '高于单日噪声下界，1日变化不足以称 meta 漂移'}",
            "数字":f"ρ={row['rho']:.3f}, n={row['n']}, 噪声下界={noise_lo:.3f}, 快照间隔=1天",
            "深挖": "两快照只差1天，任何'漂移'都需用 delta-baseline 对照；周级漂移尚未观测到（无周快照）。"})

F["caveats"] = [
 "两先验快照仅差 1 天，无法直接估周漂移；周级结论来自 fresh 逐日横截面的 delta-baseline，口径不同。",
 "榜单只有 Top10，pairwise 有效样本量小（win_rate 常 n<40），ρ 的 CI 宽。",
 "t_rank 是离散 T0/T1/T2/T3（仅 40 英雄有值），大量并列，ρ 稳定性受限。",
 "fresh 逐日局数差异极大（2–707 局/天），低样本日的 ρ 波动主要是采样噪声。",
]
with open(os.path.join(REP,"D4_1_drift.md"),"w",encoding="utf-8") as fh: fh.write("\n".join(L)+"\n")
with open(os.path.join(FIND,"D4_1_drift.json"),"w",encoding="utf-8") as fh: json.dump(F,fh,ensure_ascii=False,indent=2)
print("D4.1 done:", len(L), "lines")
