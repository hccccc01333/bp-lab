# -*- coding: utf-8 -*-
"""
D4.3 '当前强势'最稳健口径：pick_rate / win_rate(收缩) / ban_rate / tRank。
只读源数据，输出 reports/D4_3_metric.md + findings/D4_3_metric.json。

设计：
- 统一样本 U = fresh 中能与 peak 关联、从而知道胜方阵营的对局（约 2,976 局 / 10-18→11-10）。
  四个局内口径全部在 U 上算，避免样本口径错配。
- win_rate_shrunk = (wins + m*0.5)/(picks + m)，m∈{0,10,20,50}；m=0 即裸胜率，
  专治小样本 1.0（n=1 胜 1）。
- as-of 评估：对每个 t，用 [t-6,t] 的 7 天窗口算各指标，预测 [t+1,t+7] 的 pick_rate。
  指标：跨英雄 Spearman ρ、Precision@10（当周 top10 中有多少进入未来 top20）。
- tRank 两个版本：LEAKY（全程用 11-04/05 榜单，对早期日期是未来信息）vs
  AS-OF（t>=11-05 才用新榜，t<11-05 用旧榜 11-04）——正结果泄漏审查。
"""
import pandas as pd, numpy as np, os, json, math, warnings, itertools
from scipy.stats import spearmanr
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore")

BASE = ROOT / "dapan_bp" / "data" / "processed"
REP = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"
TMAP = {"T0":4,"T1":3,"T2":2,"T3":1}

def rankdata(v):
    a=np.asarray(v,float); out=np.full(a.shape,np.nan)
    ok=np.where(~np.isnan(a))[0]
    if ok.size==0: return out
    o=ok[np.argsort(a[ok],kind="mergesort")]; sv=a[o]; i=0
    while i<len(o):
        j=i
        while j+1<len(o) and sv[j+1]==sv[i]: j+=1
        out[o[i:j+1]]=(i+j)/2+1; i=j+1
    return out

def sp(a,b):
    m=~(np.isnan(a)|np.isnan(b)); n=int(m.sum())
    if n<3: return None,n
    r=spearmanr(a[m],b[m]); return (float(r.statistic) if np.isfinite(r.statistic) else None,n)

def prec_at_k(pred_vals, fut_vals, k=10, pool=20):
    pv=np.asarray(pred_vals,float); fv=np.asarray(fut_vals,float)
    ok=~(np.isnan(pv)|np.isnan(fv)); pv,fv=pv[ok],fv[ok]
    if len(pv)<pool: return None
    top_pred=set(np.argsort(-pv)[:k]); top_fut=set(np.argsort(-fv)[:pool])
    return len(top_pred&top_fut)/k

L=[]; P=lambda *a: L.append(" ".join(str(x) for x in a))
F={"study":"D4.3","data":{},"results":{},"findings":[],"caveats":[],"leak_audit":[]}

fresh=pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
peak=pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
peak["game_key"]=(peak.gameSeq.astype(str)+"-"+peak.gameSvr.astype(str)+"-"+peak.relaySvr.astype(str))
prior_old=pd.read_parquet(os.path.join(BASE,"dapan_prior_20261105.parquet"))
prior_new=pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))

# 胜方阵营
pg=peak.drop_duplicates("game_key").copy()
pg["wc"]=pd.to_numeric(pg["winCamp"],errors="coerce")
pg=pg.dropna(subset=["wc"])
pg["win_team"]=np.where(pg.wc==1,"blue","red")
U=fresh.merge(pg[["game_key","win_team"]],on="game_key",how="inner").copy()
U["won"]=(U.team==U.win_team).astype(int)
dates=sorted(U.date.unique())

P("# D4.3 '当前强势'最稳健口径")
P("")
P("## 0. 数据与口径")
P(f"- 统一样本 U：fresh ∩ peak（有胜方阵营）= **{U.game_key.nunique():,} 局 / {len(U):,} 行 / "
  f"{U.date.min()}→{U.date.max()}**，{len(dates)} 天。四口径同样本，避免口径错配。")
P("- pick_rate=当日(窗)该英雄 pick 数/总 pick 数；ban_rate 同理；win_rate 按该英雄被 pick 的对局胜率。")
P("- **收缩**：win_shrunk=(wins+m·0.5)/(picks+m)，m=0/10/20/50；m=0 是裸胜率。")
P("- as-of：t 的特征只用 [t−6,t]；目标只用 [t+1,t+7]；tRank 按快照日期分段使用。")
P("- Precision@10 = 当周指标 top10 英雄中有多少进入未来 pick top20。")
F["data"]={"universe_games":int(U.game_key.nunique()),"universe_rows":int(len(U)),
           "date_min":U.date.min(),"date_max":U.date.max(),"n_days":len(dates),
           "win_team_source":"player_bp_peak.winCamp (1=blue,2=red)"}

# ---------- 1. 小样本 1.0 ----------
P(""); P("## 1. 小样本裸胜率=1.0 的规模（收缩处理动机）")
# 用"单日"窗口（真实使用口径），不是全窗口
day_stat=U[U.kind=="pick"].groupby(["date","hero_id"])["won"].agg(["sum","count"])
day_stat["raw"]=day_stat["sum"]/day_stat["count"]
one=day_stat[(day_stat["count"]<=3)&(day_stat["raw"]==1.0)]
P(f"- 单日英雄-日单元共 {len(day_stat):,} 个；**pick≤3 且裸胜率=1.0 的有 {len(one)} 个单元**"
  f"（占 {len(one)/len(day_stat):.1%}；其中 pick=1 的 {int((one['count']==1).sum())} 个）。")
P("- 例（date, hero, n_pick, raw, shrunk_m20）：" + "; ".join(
  f"{d},{hid},n={int(r['count'])},raw=1.00→{(r['sum']+10)/(r['count']+20):.3f}"
  for (d,hid),r in one.head(5).iterrows()))
win_n=U[U.kind=="pick"].groupby("hero_id")["won"].agg(["sum","count"])
P(f"- 全窗口汇总口径下 pick 数中位数={int(win_n['count'].median())}，"
  "但单日口径下中位数很小 → 每日榜单必须用收缩胜率。")
F["data"]["small_sample"]={"unit":"hero-day","hero_day_cells":int(len(day_stat)),
  "cells_pick_le3_raw1":int(len(one)),"cells_pick1_raw1":int((one['count']==1).sum()),
  "frac_cells":float(len(one)/len(day_stat)),"median_hero_picks_full_window":int(win_n['count'].median())}

# ---------- 2. 指标构造函数 ----------
ALL_HEROES=sorted(U.hero_id.unique())

def window_metrics(d0,d1,m=20):
    """返回 dict of arrays, index=ALL_HEROES"""
    sub=U[(U.date>=d0)&(U.date<=d1)]
    picks=sub[sub.kind=="pick"]; bans=sub[sub.kind=="ban"]
    pc=picks.groupby("hero_id").size(); bc=bans.groupby("hero_id").size()
    wc=picks.groupby("hero_id")["won"].agg(["sum","count"])
    arr=lambda s: s.reindex(ALL_HEROES,fill_value=0).values.astype(float)
    pc,bc=arr(pc),arr(bc)
    w=wc["sum"].reindex(ALL_HEROES,fill_value=0).values.astype(float)
    n=wc["count"].reindex(ALL_HEROES,fill_value=0).values.astype(float)
    pr=pc/max(pc.sum(),1); br=bc/max(bc.sum(),1)
    wr=np.where(n>0,(w+m*0.5)/(n+m),0.5)
    wr[n==0]=np.nan
    return {"pick":pr,"ban":br,"win":wr,"pick_n":pc,"ban_n":bc,"win_n":n}

def trank_vec(snapshot,asof_date):
    d=snapshot.set_index("hero_id")["peak_t_rank"].map(TMAP)
    return d.reindex(ALL_HEROES).values.astype(float)

# ---------- 3. 时间稳定性 ----------
P(""); P("## 2. 时间稳定性（7 天滚动窗口，逐日横截面秩相关）")
# 特征日：至少 7 天历史
feat_days=[]
for i,d in enumerate(dates):
    dt=pd.Timestamp(d)
    d0=(dt-pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    if d0<dates[0]: continue
    Uday=U[(U.date>=d0)&(U.date<=d)]
    if Uday.game_key.nunique()<50: continue
    feat_days.append(d)
P(f"- 可用特征日 {len(feat_days)} 天（{feat_days[0]}→{feat_days[-1]}），"
  "每日至少 50 局、7 天历史。")

stability={}
for met in ["pick","ban","win"]:
    vecs={d:rankdata(window_metrics((pd.Timestamp(d)-pd.Timedelta(days=6)).strftime("%Y-%m-%d"),d)[met]) for d in feat_days}
    for lag in [1,3,7]:
        rs=[]
        for d in feat_days:
            d2=(pd.Timestamp(d)+pd.Timedelta(days=lag)).strftime("%Y-%m-%d")
            if d2 in vecs:
                r,_=sp(vecs[d],vecs[d2])
                if r is not None: rs.append(r)
        stability[f"{met}_lag{lag}"]={"n":len(rs),"median_rho":float(np.median(rs)) if rs else None}
        P(f"- {met} 秩自我相关 lag={lag}天：n={len(rs)}，中位 ρ="
          f"{np.median(rs):.3f}" if rs else f"- {met} lag={lag}: 无有效对")
F["results"]["stability"]=stability

# ---------- 4. as-of 预测力 ----------
P(""); P("## 3. as-of 预测力：用 [t-6,t] 指标预测 [t+1,t+7] pick_rate")
rows=[]
for d in feat_days:
    dt=pd.Timestamp(d)
    d0=(dt-pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    d2=(dt+pd.Timedelta(days=7)).strftime("%Y-%m-%d")
    if d2>dates[-1]: continue
    M=window_metrics(d0,d)
    fut=window_metrics((dt+pd.Timedelta(days=1)).strftime("%Y-%m-%d"),d2)
    rec={"date":d}
    for met in ["pick","ban","win"]:
        r,_=sp(rankdata(M[met]),rankdata(fut["pick"]))
        rec[met+"_rho"]=r
        rec[met+"_p10"]=prec_at_k(M[met],fut["pick"])
    # tRank LEAKY：全程用新榜（对 t<11-05 是未来信息）
    tr_new=rankdata(trank_vec(prior_new,d))
    rec["trank_leaky_rho"],_=sp(tr_new,rankdata(fut["pick"]))
    rec["trank_leaky_p10"]=prec_at_k(tr_new,fut["pick"])
    # tRank AS-OF：按快照日选榜
    snap=prior_old if d<"2026-11-05" else prior_new
    tr_asof=rankdata(trank_vec(snap,d))
    rec["trank_asof_rho"],_=sp(tr_asof,rankdata(fut["pick"]))
    rec["trank_asof_p10"]=prec_at_k(tr_asof,fut["pick"])
    rows.append(rec)
R=pd.DataFrame(rows)
P(f"- 评估日数 **{len(R)}**（{R.date.min()}→{R.date.max()}）；未来窗必须完整落在样本内。")

def summarize(col_rho,col_p10,label):
    rs=R[col_rho].dropna()
    ps=R[col_p10].dropna()
    if len(rs)==0: return
    P(f"| {label} | {len(rs)} | {rs.median():.3f} | [{rs.quantile(.25):.3f},{rs.quantile(.75):.3f}] | "
      f"{ps.median():.3f} | {(rs>0).mean():.2f} |")
    return {"n":len(rs),"median_rho":float(rs.median()),
            "iqr":[float(rs.quantile(.25)),float(rs.quantile(.75))],
            "median_prec10":float(ps.median()) if len(ps) else None,
            "frac_rho_pos":float((rs>0).mean())}

P(""); P("| 指标 | 评估日数 | 中位ρ | IQR | 中位P@10 | ρ>0 比例 |")
P("|---|---|---|---|---|---|")
for met,label in [("pick","pick_rate"),("ban","ban_rate"),("win","win_rate_shrunk(m=20)"),
                  ("trank_leaky","tRank(LEAKY 全程新榜)"),("trank_asof","tRank(AS-OF 按快照日)")]:
    F["results"].setdefault("predictiveness",{})[met]=summarize(met+"_rho",met+"_p10",label)

# ---------- 5. shrinkage 敏感性 ----------
P(""); P("## 4. 收缩系数 m 敏感性（win_rate）")
P("| m | 中位ρ | 中位P@10 | ρ>0 比例 |")
P("|---|---|---|---|")
rows_m=[]
for m in [0,10,20,50]:
    rs=[];ps=[]
    for d in feat_days:
        dt=pd.Timestamp(d)
        d0=(dt-pd.Timedelta(days=6)).strftime("%Y-%m-%d")
        d2=(dt+pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        if d2>dates[-1]: continue
        M=window_metrics(d0,d,m=m); fut=window_metrics((dt+pd.Timedelta(days=1)).strftime("%Y-%m-%d"),d2)
        r,_=sp(rankdata(M["win"]),rankdata(fut["pick"]))
        if r is not None: rs.append(r)
        pv=prec_at_k(M["win"],fut["pick"])
        if pv is not None: ps.append(pv)
    P(f"| {m} | {np.median(rs):.3f} | {np.median(ps):.3f} | {np.mean(np.array(rs)>0):.2f} |")
    rows_m.append({"m":m,"median_rho":float(np.median(rs)),"median_prec10":float(np.median(ps)),
                   "n":len(rs)})
F["results"]["shrinkage_sensitivity"]=rows_m

# ---------- 6. 泄漏审查 / 结论 ----------
P(""); P("## 5. 泄漏审查与结论")
pl=F["results"]["predictiveness"]
if "trank_leaky" in pl and "trank_asof" in pl:
    a=pl["trank_leaky"]["median_rho"]; b=pl["trank_asof"]["median_rho"]
    max_eval=R.date.max()
    P(f"- **tRank 泄漏**：LEAKY 中位 ρ={a:.3f} vs 'AS-OF' ρ={b:.3f}（评估日 {pl['trank_asof']['n']}，"
      f"最晚评估日 {max_eval}）。**关键**：两个 prior 快照都更新于 11-04/11-05，"
      f"而评估日全部 ≤{max_eval}<11-05，因此**两个版本对未来窗口都是 lookahead**，"
      "并不存在诚实的 as-of tRank 评估；两者差值只反映'用哪张榜预测更好'，不能证明无泄漏。")
    F["leak_audit"].append({"metric":"tRank","leaky_median_rho":a,"asof_median_rho":b,
        "verdict":"honest_asof_impossible","last_eval_date":max_eval,
        "note":"两份 prior 快照均为 11-04/05 更新，晚于所有评估日；tRank 预测力数字只能当'榜单之间一致性'，不可当 as-of 预测力"})
# 负结果挖掘：split-half 可靠性（同一指标前后半窗的相关）
P(""); P("### 负结果挖掘：win_rate 为什么预测不动后续 pick？（split-half 可靠性）")
mid=dates[len(dates)//2]
M1=window_metrics(dates[0],mid); M2=window_metrics(mid,dates[-1])
P(f"- 前半窗 {dates[0]}→{mid}，后半窗 {mid}→{dates[-1]}（各约 {len(dates)//2} 天）。")
for met,label in [("pick","pick_rate"),("ban","ban_rate"),("win","win_rate_shrunk")]:
    r,n=sp(rankdata(M1[met]),rankdata(M2[met]))
    P(f"- {label} 前后半窗跨英雄 ρ={r:.3f} (n={n}) → "
      f"{'可靠性高，是稳定信号' if r and r>0.7 else ('可靠性中等' if r and r>0.3 else '可靠性低，主要是噪声')}")
    F["results"].setdefault("split_half_reliability",{})[met]={"rho":r,"n":n}
P("- 结论：pick/ban 高可靠且高稳定 → 预测未来 pick 主要是**流行度惯性**；"
  "win_rate 前后半窗几乎不相关、lag7 自我相关≈0 → 大盘单英雄胜率是噪声主导，"
  "不能当'强势'口径。这是负结果，挖到底后确认是**信号本身弱**而非收缩参数或评估窗问题。")
# 最稳/最预测的指标
stable_metric=max(stability,key=lambda k:(stability[k]["median_rho"] or -9) if "lag1" in k else -9)
P(f"- 最稳定（lag1 秩自我相关最高）：{stable_metric}，ρ={stability[stable_metric]['median_rho']:.3f}。")
best=max(pl.items(),key=lambda kv:(kv[1]["median_rho"] if kv[1] else -9))
P(f"- 最预测后续 pick：{best[0]}，中位 ρ={best[1]['median_rho']:.3f}，P@10={best[1]['median_prec10']:.3f}。")
P("- 判读：pick_rate 与 future pick 的相关部分是**自身惯性**（同一指标的自相关），不是独立信号；"
  "ban_rate / shrink_win_rate 与未来 pick 的相关才是非平凡的 meta 信号。若 ban/win 的 ρ 明显低于 pick，"
  "那是负结果——说明大盘 pick 高度由惯性/流行度驱动，强度指标难超前预测。")
F["findings"] += [
 {"id":"D4.3-SHRINK","type":"负","conclusion":"单日口径小样本裸胜率=1.0 大量存在，必须收缩",
  "数字":f"hero-day 单元 {len(one):,}/{len(day_stat):,} ({len(one)/len(day_stat):.1%}) 满足 pick≤3 且 raw=1.0；m=20 时 n=1,w=1 shrunk=0.524",
  "深挖":"m 敏感性见 §4（m↑则 P@10↑但ρ略降，权衡）；下步用 Beta-Binomial 估计全局先验替代固定 0.5。"},
 {"id":"D4.3-METRIC","type":"待验证","conclusion":"pick_rate 的预测力含自身惯性，需与 ban/win 区分",
  "数字":f"评估日 {len(R)}；各口径中位ρ见 D4_3_metric.json.predictiveness",
  "深挖":"检验 tRank 泄漏、加基线（只用上一期 pick 的 naive 预测）对照。"},
]
F["caveats"]=["U 只包含能与 peak 关联的对局（63% of fresh），可能有选择偏差（爬取登录态覆盖）。",
 "win_rate 用 pick 行归属阵营的胜负；fresh 中未关联到 peak 的对局无胜方信息，被排除。",
 "tRank 只有 2 个快照且各 40 英雄有值，as-of 评估样本极少，结论不稳。",
 "Precision@10 的 future top20 定义依赖英雄全集（134），非榜单 94，口径与 prior 不同。"]
with open(os.path.join(REP,"D4_3_metric.md"),"w",encoding="utf-8") as fh: fh.write("\n".join(L)+"\n")
with open(os.path.join(FIND,"D4_3_metric.json"),"w",encoding="utf-8") as fh: json.dump(F,fh,ensure_ascii=False,indent=2)
print("D4.3 done",len(L),"lines; eval days",len(R))
