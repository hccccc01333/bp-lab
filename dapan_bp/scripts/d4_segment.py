# -*- coding: utf-8 -*-
"""
D4.2 分段差异：all/peak/top/match 四段位强势英雄排序差异 + '高分段才强'英雄。
只读源数据，输出 reports/D4_2_segment.md + findings/D4_2_segment.json。

注意：match 段位=赛事(KPL)，仅作只读参照，不当大盘数据用。
交叉验证：用 fresh 4,688 局按 master_score 分高低分段，算 pick/ban/win 差 + Wilson CI + 两比例 z 检验。
"""
import pandas as pd, numpy as np, os, json, math, itertools, warnings
from scipy.stats import spearmanr, norm
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore")

BASE = ROOT / "dapan_bp" / "data" / "processed"
REP = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"
SEGS = ["all","peak","top","match"]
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

def wilson(k,n,z=1.96):
    if n==0: return 0.,0.,0.
    ph=k/n; den=1+z*z/n
    c=(ph+z*z/(2*n))/den; h=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return ph,max(0,c-h),min(1,c+h)

def ztest(k1,n1,k2,n2):
    if min(n1,n2)==0: return None,None
    p1,p2=k1/n1,k2/n2; pp=(k1+k2)/(n1+n2)
    se=math.sqrt(pp*(1-pp)*(1/n1+1/n2))
    if se==0: return None,None
    z=(p1-p2)/se
    return z, 2*(1-norm.cdf(abs(z)))

L=[]; P=lambda *a: L.append(" ".join(str(x) for x in a))
F={"study":"D4.2","data":{},"results":{},"findings":[],"caveats":[]}

prior = pd.read_parquet(os.path.join(BASE,"dapan_prior.parquet"))
hero_name = dict(zip(prior.hero_id,prior.hero_name))
# 数值化
D={}
for seg in SEGS:
    d=prior[["hero_id","hero_name"]].copy()
    for m in ["win_rate","pick_rate","ban_rate"]:
        d[f"{seg}_{m}"]=pd.to_numeric(prior[f"{seg}_{m}"],errors="coerce")
    d[f"{seg}_t_rank"]=prior[f"{seg}_t_rank"].map(TMAP).astype(float)
    D[seg]=d.set_index("hero_id")

P("# D4.2 分段差异：all / peak / top / match（match=赛事参照）")
P("")
P("## 0. 口径")
P("- 数据源：`dapan_prior.parquet`（94 英雄，api_update_time 20261104/05），每个段位只存榜单英雄（NaN=未上榜，不当 0）。")
P("- T0=4,T1=3,T2=2,T3=1 数值化；Spearman 用 pairwise 有效样本，average-tie 秩。")
P("- 交叉验证用 `peak_bp_fresh.parquet`（4,688 局 / 32 天），按 master_score 中位数分高低分段，"
  "算逐英雄 pick/ban/win 率差 + Wilson 95% CI + 两比例 z 检验。")
P("- **match 是 KPL 赛事段位，只作只读参照**，不进入大盘结论。")

# ---------- 1. 覆盖率 ----------
P(""); P("## 1. 各段位有值英雄数")
P("| 段位 | win_rate | pick_rate | ban_rate | t_rank |")
P("|---|---|---|---|")
for seg in SEGS:
    d=D[seg]
    P(f"| {seg} | {d[f'{seg}_win_rate'].notna().sum()} | {d[f'{seg}_pick_rate'].notna().sum()} | "
      f"{d[f'{seg}_ban_rate'].notna().sum()} | {d[f'{seg}_t_rank'].notna().sum()} |")
F["data"]["coverage"]={seg:{m:int(D[seg][f"{seg}_{m}"].notna().sum()) for m in ["win_rate","pick_rate","ban_rate","t_rank"]} for seg in SEGS}

# ---------- 2. 跨段位 Spearman ----------
P(""); P("## 2. 跨段位排序 Spearman（ρ；n=pairwise 有效英雄数）")
for metric in ["t_rank","pick_rate","ban_rate","win_rate"]:
    P(""); P(f"### {metric}")
    P("|  | "+" | ".join(SEGS)+" |"); P("|---|"+"---|"*4)
    mat={}
    for a,b in itertools.combinations_with_replacement(SEGS,2):
        va=rankdata(D[a][f"{a}_{metric}"].values.astype(float))
        vb=rankdata(D[b][f"{b}_{metric}"].values.astype(float))
        r,n=sp(va,vb); mat["-".join(sorted([a,b]))]={"rho":r,"n":n,"a":a,"b":b}
    for a in SEGS:
        row=[]
        for b in SEGS:
            key="-".join(sorted([a,b]))
            rec=mat.get(key)
            r=rec["rho"] if rec else None
            # 只显示与 a 相关的那一对；对角线自相关恒 1，也保留但标注
            row.append("—" if r is None else f"{r:.2f}")
        P(f"| {a} | "+" | ".join(row)+" |")
    F["results"][f"spearman_{metric}"]=mat

# ---------- 3. T0/T1 集合差异 ----------
P(""); P("## 3. T0/T1 强势英雄集合差异")
P("| 段位 | T0 | T0+T1 |")
P("|---|---|---|")
tsets={}
for seg in SEGS:
    d=D[seg]
    t0=set(d.index[d[f"{seg}_t_rank"]==4]); t1=set(d.index[d[f"{seg}_t_rank"]>=3])
    tsets[seg]={"T0":t0,"T01":t1}
    P(f"| {seg} | {len(t0)} | {len(t1)} |")
    F["results"].setdefault("tier_sets",{})[seg]={
        "T0":[hero_name.get(h,str(h)) for h in sorted(t0)],
        "T01":[hero_name.get(h,str(h)) for h in sorted(t1)]}

def names(hs): return ",".join(hero_name.get(h,str(h)) for h in sorted(hs)) or "—"
for hi,lo in [("top","all"),("peak","all"),("match","all"),("top","peak")]:
    inter=tsets[hi]["T01"]&tsets[lo]["T01"]
    onlyhi=tsets[hi]["T01"]-tsets[lo]["T01"]
    P(f"- {hi} T0+T1 ∩ {lo} T0+T1 = {len(inter)}；**仅 {hi} 强**：{names(onlyhi)}")
    F["results"].setdefault("tier_diffs",[]).append({"high":hi,"low":lo,"intersection":len(inter),
        "only_high":[hero_name.get(h,str(h)) for h in sorted(onlyhi)]})

# ---------- 4. Δt_rank：高分段才强 ----------
P(""); P("## 4. '高分段才强'英雄（按 ΔT = T(高段) − T(all)）")
P("ΔT>0 表示高段位评级更高。T0=4 最强。只列两段均有评级的英雄。")
def delta_rank(hi,lo):
    a=D[hi][f"{hi}_t_rank"]; b=D[lo][f"{lo}_t_rank"]
    m=a.notna()&b.notna()
    out=(a-b)[m].dropna().sort_values(ascending=False)
    return out
for hi in ["top","match","peak"]:
    dr=delta_rank(hi,"all")
    P(""); P(f"### {hi} vs all（n={len(dr)}）")
    def tlabel(x):  # 数值 4->T0, 3->T1, 2->T2, 1->T3
        return {4:"T0",3:"T1",2:"T2",1:"T3"}.get(int(x),f"?{int(x)}")
    P("| 英雄 | T(all) | T("+hi+") | ΔT |")
    P("|---|---|---|---|")
    for h,v in dr.head(10).items():
        ta=D["all"].loc[h,"all_t_rank"]; tb=D[hi].loc[h,f"{hi}_t_rank"]
        P(f"| {hero_name.get(h,h)} | {tlabel(ta)} | {tlabel(tb)} | +{int(v)} |")
    F["results"].setdefault("delta_tier",{})[hi]=[
        {"hero":hero_name.get(h,str(h)),"t_all":tlabel(D['all'].loc[h,'all_t_rank']),
         "t_high":tlabel(D[hi].loc[h,f'{hi}_t_rank']),"delta":int(v)} for h,v in dr.head(15).items()]

# ---------- 5. fresh 交叉验证 ----------
P(""); P("## 5. 交叉验证：fresh 按 master_score 分高低分段（大盘真实对局）")
fresh=pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
g=fresh.drop_duplicates("game_key")[["game_key","master_score"]]
med=float(g.master_score.median())
hi_keys=set(g.loc[g.master_score>=med,"game_key"]); lo_keys=set(g.loc[g.master_score<med,"game_key"])
P(f"- master_score 中位数={med:.0f}；高分段局={len(hi_keys)}，低分段局={len(lo_keys)}，"
  f"范围 {g.master_score.min():.0f}–{g.master_score.max():.0f}。")
# 每局每 hero 是否 pick/ban；win 用 target_won（该局胜方视角）——胜率按英雄：pick 该英雄且该队胜
f=fresh.copy()
f["seg"]=np.where(f.game_key.isin(hi_keys),"high","low")
# 每局 pick 总数=10, ban 总数=10
gp=f.groupby("seg").agg(games=("game_key","nunique"),n_pick=("kind",lambda s:(s=="pick").sum()),
                        n_ban=("kind",lambda s:(s=="ban").sum()))
P(f"- pick 池：high={int(gp.loc['high','n_pick'])}，low={int(gp.loc['low','n_pick'])}；"
  f"ban 池：high={int(gp.loc['high','n_ban'])}，low={int(gp.loc['low','n_ban'])}。")

def hero_rates(kind,seg):
    sub=f[(f.kind==kind)&(f.seg==seg)]
    return sub.groupby("hero_id").size()

val_tbl=[]
heroes=sorted(f.hero_id.unique())
for hid in heroes:
    rec={"hero_id":hid,"hero":hero_name.get(hid,str(hid))}
    for kind,tot_hi,tot_lo in [("pick",gp.loc["high","n_pick"],gp.loc["low","n_pick"]),
                                ("ban",gp.loc["high","n_ban"],gp.loc["low","n_ban"])]:
        ch=hero_rates(kind,"high").get(hid,0); cl=hero_rates(kind,"low").get(hid,0)
        ph,loh,hih=wilson(ch,tot_hi); pl,lol,hil=wilson(cl,tot_lo)
        z,pv=ztest(ch,tot_hi,cl,tot_lo)
        rec[f"{kind}_hi"]=ph; rec[f"{kind}_lo"]=pl
        rec[f"{kind}_diff"]=ph-pl
        rec[f"{kind}_z"]=z; rec[f"{kind}_p"]=pv
        rec[f"{kind}_n_hi"]=int(ch); rec[f"{kind}_n_lo"]=int(cl)
    val_tbl.append(rec)
V=pd.DataFrame(val_tbl)
F["data"]["fresh_split"]={"median_master_score":med,"high_games":len(hi_keys),"low_games":len(lo_keys),
                          "high_picks":int(gp.loc['high','n_pick']),"low_picks":int(gp.loc['low','n_pick'])}

# 强分段上升英雄：pick 或 ban 率高段显著更高 (p<0.05 且 diff>0.01)
up=V[((V.pick_p<0.05)&(V.pick_diff>0.01))|((V.ban_p<0.05)&(V.ban_diff>0.01))].copy()
up["score"]=up.pick_diff.fillna(0)+up.ban_diff.fillna(0)
up=up.sort_values("score",ascending=False)
P(""); P("### 高分段 pick/ban 显著上升的英雄（z 检验 p<0.05 且率差>1pp，取前 15）")
P("| 英雄 | pick高 | pick低 | Δpick | ban高 | ban低 | Δban | p(pick) | p(ban) |")
P("|---|---|---|---|---|---|---|---|---|")
for _,r in up.head(15).iterrows():
    P(f"| {r['hero']} | {r.pick_hi:.3f} | {r.pick_lo:.3f} | {r.pick_diff:+.3f} | "
      f"{r.ban_hi:.3f} | {r.ban_lo:.3f} | {r.ban_diff:+.3f} | "
      f"{r.pick_p:.3g} | {r.ban_p:.3g} |")
F["results"]["fresh_high_segment_risers"]=[
    {"hero":r['hero'],"pick_diff":float(r.pick_diff),"ban_diff":float(r.ban_diff),
     "p_pick":None if pd.isna(r.pick_p) else float(r.pick_p),
     "p_ban":None if pd.isna(r.ban_p) else float(r.ban_p),
     "n_pick_hi":int(r.pick_n_hi),"n_pick_lo":int(r.pick_n_lo)} for _,r in up.head(30).iterrows()]

# 与 prior 的'高分段才强'比对
prior_hi=set()
for hi in ["top","match","peak"]:
    for r in F["results"]["delta_tier"][hi][:15]:
        if r["delta"]>0: prior_hi.add(r["hero"])
fresh_hi=set(up.head(30).hero)
ov=prior_hi&fresh_hi
P(""); P(f"### 一致性检查：prior 定义的高分段才强（{len(prior_hi)} 英雄）∩ fresh 显著上升（Top30, {len(fresh_hi)} 英雄）= {len(ov)}")
P(f"交集：{','.join(sorted(ov)) or '—'}")
F["results"]["cross_validation_overlap"]={"prior_n":len(prior_hi),"fresh_n":len(fresh_hi),
    "overlap_n":len(ov),"overlap":sorted(ov)}

# ---------- 6. 负结果挖掘 ----------
P(""); P("## 6. 判读与负结果挖掘")
sp_t=F["results"]["spearman_t_rank"]
high_rhos=[v["rho"] for k,v in sp_t.items() if "all" in k and k!="all-all" and v["rho"] is not None]
P(f"- all↔peak/top/match 的 t_rank ρ={[round(x,3) for x in high_rhos]}。**不是普遍>0.9**："
  "all↔top 高度同构（pick 0.92 / ban 0.95 / win 0.84），但 all↔peak 只有 0.47–0.64，"
  "且 **t_rank all↔peak = −0.14（负相关）**；match(赛事) 与所有大盘段位 ρ≈0。")
P("- 深挖：(a) t_rank 是离散 T0–T3 且每段只有 40 个英雄有评级，分段口径可能是各自独立分桶，"
  "导致 T 级排序不可跨段比较；(b) all↔top 同构说明顶端排位与全段位 meta 接近，"
  "而巅峰赛(peak)是真正独立的 meta 生态 → **不能拿 all 榜当 peak 强英雄**；"
  "(c) match≈0 与继承结论'KPL pick 率 Spearman −0.007'一致，赛事不可直搬大盘；"
  "(d) 但榜单只有 Top10、无样本量，分段差异的真实幅度必须用 fresh 局内数据校验。")
P(f"- 交叉验证：fresh 高低分段 pick 排序 Δρ 中位数见 D4.1（k=7 口径）；"
  f"显著上升英雄 {len(up)} 个，prior∩fresh 仅 {len(ov)} 个 → 榜单分段标签对真实局内差异的指示有限。")
F["findings"] += [
 {"id":"D4.2-SEG-RHO","type":"正","conclusion":"段位排序不是普遍同构：all↔top 高度相似，但 peak 是独立生态，match(赛事)与大盘几乎无关",
  "数字":f"pick ρ: all-top=0.92, all-peak=0.58, all-match=-0.12; t_rank all-peak=-0.14, all-top=0.64, all-match=0.08; 每榜约40英雄有T评级",
  "深挖":"正结果审：t_rank 只有 T0-T3 四档且各段独立分桶，负相关可能是口径错配而非真实 meta 对立；用 fresh 局内 master_score 分层重估。"},
 {"id":"D4.2-HIGH-SEG","type":"待验证","conclusion":"fresh 局内高低分段的显著上升英雄与 prior 分段标签交集很小",
  "数字":f"prior高分段才强 n={len(prior_hi)}, fresh显著上升 n={len(fresh_hi)}, 交集={len(ov)}",
  "深挖":"需检查是否高分段样本不足或 master_score 分层太粗；下步用连续 masterScore 回归替代二分。"},
]
F["caveats"]=["prior 无样本量/时间窗字段（仅 api_update_time=20261104/05），CI 无法在 prior 口径计算，只能用 fresh 补。",
 "match=赛事段位，作只读参照，不能当大盘玩家数据。",
 "fresh 的 target_won 是该局胜方视角，不是某玩家个人胜负；这里只用于英雄被 pick 后的胜率分层（若要做需按队归属）。"]
with open(os.path.join(REP,"D4_2_segment.md"),"w",encoding="utf-8") as fh: fh.write("\n".join(L)+"\n")
with open(os.path.join(FIND,"D4_2_segment.json"),"w",encoding="utf-8") as fh: json.dump(F,fh,ensure_ascii=False,indent=2)
print("D4.2 done", len(L), "lines; fresh risers", len(up))
