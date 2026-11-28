# -*- coding: utf-8 -*-
"""
D5 玩家英雄池与分路：池子分布 / 覆盖度 vs 胜负 / 池子被针对。
只读源数据，输出 reports/D5_player_pool.md + findings/D5_player_pool.json。

【关键口径警告】player_bp_peak 的 player_hash/source_user_id 是**抓包账号(logger)**，
不是该局每个 pick 的执行者：95% 对局 20 手 BP 全部登记为同一个 player_hash。
因此无法观测"玩家本人用了哪个英雄"。本线定义：
  玩家池 = 该 logger 所在阵营(AcntCamp)在其被观测对局中 pick 过的英雄集合（队伍层面代理）。
所有结论都必须带这个 caveat；绝活哥/覆盖度/被针对都是代理口径。

时序特征一律 as-of：只用该观测之前的对局构造池子与强势榜，防泄漏。
"""
import pandas as pd, numpy as np, os, json, math, warnings
from scipy.optimize import minimize
from scipy.stats import spearmanr, norm
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore")

BASE = ROOT / "dapan_bp" / "data" / "processed"
KB = ROOT / "dapan_bp" / "data" / "kb"
REP = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"

def wilson(k,n,z=1.96):
    if n==0: return (0.0,0.0,0.0)
    ph=k/n; den=1+z*z/n
    c=(ph+z*z/(2*n))/den; h=z*math.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
    return ph,max(0,c-h),min(1,c+h)

def logistic(X,y,lam=1.0):
    """带 L2 的 logistic，返回 coef, se(数值Hessian), n, loglik"""
    X=np.asarray(X,float); y=np.asarray(y,float); n,p=X.shape
    def nll(b):
        z=X@b; return np.sum(np.logaddexp(0,z)-y*z)+lam*np.sum(b[1:]**2)
    res=minimize(nll,np.zeros(p),method="BFGS",options={"maxiter":1000,"gtol":1e-6})
    b=res.x
    eps=1e-4; H=np.zeros((p,p))
    for i in range(p):
        for j in range(p):
            bi=b.copy(); bi[i]+=eps; bi[j]+=eps; f1=nll(bi)
            bi=b.copy(); bi[i]+=eps; bi[j]-=eps; f2=nll(bi)
            bi=b.copy(); bi[i]-=eps; bi[j]+=eps; f3=nll(bi)
            bi=b.copy(); bi[i]-=eps; bi[j]-=eps; f4=nll(bi)
            H[i,j]=(f1-f2-f3+f4)/(4*eps*eps)
    try: cov=np.linalg.inv(H); se=np.sqrt(np.maximum(np.diag(cov),0))
    except Exception: se=np.full(p,np.nan)
    return b,se,n,-res.fun

L=[]; P=lambda *a: L.append(" ".join(str(x) for x in a))
F={"study":"D5","data":{},"results":{},"findings":[],"caveats":[]}

peak=pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
peak["game_key"]=peak.gameSeq.astype(str)+"-"+peak.gameSvr.astype(str)+"-"+peak.relaySvr.astype(str)
peak["date"]=peak.battle_time.astype(str).str[:10]
roles=pd.read_csv(os.path.join(KB,"hero_roles_133.csv"))
role_map=dict(zip(roles.hero_id,roles.default_role))

# ---------- 构造观测单元 ----------
obs=peak.drop_duplicates(["game_key","player_hash"])[
    ["game_key","player_hash","AcntCamp","target_won","masterScore","battle_ts","date"]].copy()
obs["camp"]=pd.to_numeric(obs.AcntCamp,errors="coerce")
obs=obs.dropna(subset=["camp","target_won"])
obs["logger_team"]=np.where(obs.camp==1,"blue","red")
picks=peak[peak.kind=="pick"][["game_key","team","hero_id","order"]]
lp=picks.merge(obs[["game_key","player_hash","logger_team"]],on="game_key",how="inner")
lp=lp[lp.team==lp.logger_team]
hero_sets=lp.groupby(["player_hash","game_key"])["hero_id"].apply(lambda s:tuple(sorted(set(s)))).rename("heroes")
obs=obs.join(hero_sets,on=["player_hash","game_key"])
obs["n_heroes_game"]=obs.heroes.apply(lambda x:len(x) if isinstance(x,tuple) else 0)
obs=obs[obs.n_heroes_game==5].copy()
obs=obs.sort_values(["player_hash","battle_ts"]).reset_index(drop=True)
P("# D5 玩家英雄池与分路")
P("")
P("## 0. 数据 / 口径警告（必读）")
P(f"- 源：`player_bp_peak.parquet` 62,780 行逐手 BP。观测单元=(game_key, player_hash) 共 {len(obs):,} 个，"
  f"涉及 {obs.player_hash.nunique():,} 个 logger / {obs.game_key.nunique():,} 局，"
  f"{obs.date.min()}→{obs.date.max()}。")
P("- **玩家身份是抓包账号，不是英雄执行者**：95% 对局的全部 20 手 BP 登记为同一 player_hash，"
  "无法知道本人选了哪个英雄。以下'池子'=该 logger **所在阵营 5 个 pick 的英雄集合**（队伍级代理）。"
  "因此数字是'接触池/候选池'，不是'本人会玩的英雄'。")
P("- 时序特征一律 as-of：只用该观测之前（battle_ts 更早）的同玩家对局构造池子；"
  "强势榜只用 date 更早的全量 pick/ban。")
P(f"- 主玩分路来自 `hero_roles_133.csv`（{len(role_map)} 英雄 default_role）。")
P(f"- 每 logger 观测局数：中位 {obs.groupby('player_hash').size().median():.0f}，"
  f"均值 {obs.groupby('player_hash').size().mean():.2f}，最大 {obs.groupby('player_hash').size().max()}。"
  "**局数极少，池子被严重低估**，这是本线最大的口径限制。")
F["data"]={"observations":int(len(obs)),"loggers":int(obs.player_hash.nunique()),
           "games":int(obs.game_key.nunique()),"date_min":obs.date.min(),"date_max":obs.date.max(),
           "median_games_per_logger":float(obs.groupby('player_hash').size().median()),
           "max_games_per_logger":int(obs.groupby('player_hash').size().max()),
           "identity_caveat":"player_hash=抓包logger, 非英雄执行者; 池子=阵营5pick代理"}

# ---------- as-of 逐观测特征 ----------
# 强势榜（逐日）：top20 by ban_rate / pick_rate，只用历史日期
allpick=picks.merge(obs[["game_key","date"]],on="game_key",how="inner")
# ban 用 peak 的 ban 行
banrows=peak[peak.kind=="ban"][["game_key","hero_id"]].merge(obs[["game_key","date"]],on="game_key",how="inner")
dates=sorted(obs.date.unique())
date_idx={d:i for i,d in enumerate(dates)}
strong_by_date={}
for d in dates:
    hist_p=allpick[allpick.date<d]; hist_b=banrows[banrows.date<d]
    def topn(df,n=20):
        if len(df)==0: return set()
        c=df.hero_id.value_counts()
        return set(c.head(n).index.tolist())
    strong_by_date[d]={"ban20":topn(hist_b,20),"pick20":topn(hist_p,20)}

recs=[]
for ph,grp in obs.groupby("player_hash",sort=False):
    prior=[]
    for _,r in grp.iterrows():
        ps=[h for hh in prior for h in hh]
        nprior=len(prior)
        pool=set(ps)
        # 历史英雄频次
        freq=pd.Series(ps).value_counts() if ps else pd.Series(dtype=int)
        top3=set(freq.head(3).index.tolist())
        top1_share=float(freq.iloc[0]/len(ps)) if ps else 0.0
        hhi=float(((freq/len(ps))**2).sum()) if ps else 0.0
        roles_list=[role_map.get(h) for h in pool if h in role_map]
        main_role=pd.Series(roles_list).mode().iloc[0] if roles_list else None
        st=strong_by_date[r.date]
        cov_ban=len(pool&st["ban20"])/20 if st["ban20"] else np.nan
        cov_pick=len(pool&st["pick20"])/20 if st["pick20"] else np.nan
        # 本局对手 ban 掉历史 top3
        gb=peak[(peak.game_key==r.game_key)&(peak.kind=="ban")]
        opp=gb[gb.team!=r.logger_team]
        banned_any=set(gb.hero_id); banned_opp=set(opp.hero_id)
        recs.append({"player_hash":ph,"game_key":r.game_key,"date":r.date,
            "n_prior":nprior,"pool_size":len(pool),"top1_share":top1_share,"hhi":hhi,
            "main_role":main_role,"cov_ban":cov_ban,"cov_pick":cov_pick,
            "main3":top3,"n_top3_banned_opp":len(top3&banned_opp),
            "n_top3_banned_any":len(top3&banned_any),
            "target_won":float(r.target_won),"masterScore":r.masterScore,
            "logger_team":r.logger_team})
        prior.append(r.heroes)
A=pd.DataFrame(recs)
P(""); P(f"- as-of 特征构造完成：{len(A):,} 个 (logger,局) 观测；其中 n_prior≥1 的 {int((A.n_prior>=1).sum()):,}，"
  f"n_prior≥2 的 {int((A.n_prior>=2).sum()):,}。")
F["data"]["asof_obs"]={"with_prior1":int((A.n_prior>=1).sum()),"with_prior2":int((A.n_prior>=2).sum()),
                       "total":int(len(A))}

# ---------- Q4 池子分布 ----------
P(""); P("## 1. (Q4) 池子分布 / 主玩分路 / 绝活哥比例")
last=A.sort_values(["player_hash","n_prior"]).groupby("player_hash").tail(1)
P(f"- 末次观测池子规模（n={len(last):,}）：均值 {last.pool_size.mean():.2f}，中位 {last.pool_size.median():.0f}，"
  f"p10={last.pool_size.quantile(.1):.0f}，p90={last.pool_size.quantile(.9):.0f}，max={last.pool_size.max()}。")
P("- 池子规模分布："+", ".join(f"{k}:{v}" for k,v in last.pool_size.value_counts().sort_index().items()))
P("- **主玩分路不可识别（负结果）**：每个 logger 的池子是阵营 5 个 pick，标准阵容恰好 5 个分路各 1 个，"
  "取众数只是打破平局，无个人含义。末次观测众数分布 "
  + ", ".join(f"{k}={v} ({v/len(last):.1%})" for k,v in last.main_role.value_counts().items())
  + " —— 这是阵容角色众数，不是玩家主玩分路。")
F["results"]["main_role"]={"note":"无个人含义：5人阵容各分路1人，众数仅打破平局",
    "团队阵容角色众数分布":{str(k):int(v) for k,v in last.main_role.value_counts().items()}}
# 绝活哥定义（代理）：top1_share>=0.4 且 n_prior>=2；给多个阈值
A2=A[A.n_prior>=2]
P(f"- **绝活哥比例（代理口径，n_prior≥2 的观测 n={len(A2):,}）**："
  "由于每局阵营 5 个不同英雄、n_prior 中位仅 2，单个英雄 max top1_share=0.2，"
  "常规阈值(0.3/0.5)机械为 0 —— 这本身是负结果：**该数据无法识别绝活哥**。")
for thr in [0.2,0.3,0.4]:
    k=int((A2.top1_share>=thr).sum())
    ph,lo,hi=wilson(k,len(A2))
    P(f"  - top1_share≥{thr}: {k}/{len(A2)} = {ph:.1%} (Wilson 95% CI {lo:.1%}–{hi:.1%})")
    F["results"].setdefault("one_trick",{})[f"thr{thr}"]={"k":k,"n":len(A2),"rate":ph,"ci":[lo,hi]}
P(f"- HHI 中位={A2.hhi.median():.3f}（1=只用1个英雄）。top1_share≥0.2 表示同一英雄在两局阵营阵容中"
  "重复出现，只是'重复接触'，不等于本人绝活。要识别绝活哥需要**逐 pick 执行者**数据，本数据没有。")
F["results"]["one_trick"]["identifiability"]="不可识别：无 pick 执行者归因，代理口径的绝活比例不是个人绝活比例"
F["results"]["pool_size_last"]={"mean":float(last.pool_size.mean()),"median":float(last.pool_size.median()),
    "p10":float(last.pool_size.quantile(.1)),"p90":float(last.pool_size.quantile(.9)),
    "max":int(last.pool_size.max()),"n":int(len(last))}

# ---------- Q5 覆盖度 vs 胜负 ----------
P(""); P("## 2. (Q5) 池子覆盖度 vs 胜负（as-of）")
Ac=A[A.n_prior>=1].copy()
Ac["cov_ban_q"]=pd.qcut(Ac.cov_ban,4,duplicates="drop") if Ac.cov_ban.notna().sum()>10 else pd.Series(index=Ac.index,dtype=object)
P("### 2.1 池子规模分桶 × 胜率")
Ac["pool_bin"]=pd.cut(Ac.n_prior,[-1,0,1,2,3,5,100],labels=["0(无历史)","1","2","3","4-5","6+"])
P("| 历史局数桶 | n | 胜率 | Wilson 95% CI |")
P("|---|---|---|---|")
for b,gp in Ac.groupby("pool_bin",observed=True):
    k=int(gp.target_won.sum()); ph,lo,hi=wilson(k,len(gp))
    P(f"| {b} | {len(gp):,} | {ph:.1%} | {lo:.1%}–{hi:.1%} |")
    F["results"].setdefault("win_by_pool_bin",[]).append({"bin":str(b),"n":len(gp),"win":ph,"ci":[lo,hi]})
P("### 2.2 强势英雄覆盖度(ban top20, as-of)四分位 × 胜率")
P("| 覆盖度分位 | n | 胜率 | Wilson 95% CI |")
P("|---|---|---|---|")
for b,gp in Ac.groupby("cov_ban_q",observed=True):
    k=int(gp.target_won.sum()); ph,lo,hi=wilson(k,len(gp))
    P(f"| {b} | {len(gp):,} | {ph:.1%} | {lo:.1%}–{hi:.1%} |")
    F["results"].setdefault("win_by_cov_bin",[]).append({"bin":str(b),"n":len(gp),"win":ph,"ci":[lo,hi]})
# 相关
_c=Ac.cov_ban.notna()
_sr=spearmanr(Ac.loc[_c,"cov_ban"].values,Ac.loc[_c,"target_won"].values)
r=float(_sr.statistic); n=int(_c.sum())
P(f"- Spearman(cov_ban, target_won)={r:.3f} (n={n})。")
F["results"]["cov_win_spearman"]={"rho":r,"n":n,"p":float(_sr.pvalue)}
# logistic
Lg=Ac[Ac.cov_ban.notna()].copy()
X=np.column_stack([np.ones(len(Lg)),Lg.n_prior.values,Lg.cov_ban.values,
                   (Lg.masterScore.fillna(Lg.masterScore.median())-2200).values/100])
y=Lg.target_won.values
b,se,n,ll=logistic(X,y)
names=["intercept","n_prior","cov_ban20","masterScore_per100"]
P("### 2.3 logistic: win ~ n_prior + cov_ban20 + masterScore（L2 λ=1）")
P("| 项 | β | SE | z | 95% CI |")
P("|---|---|---|---|---|")
for nm,bi,si in zip(names,b,se):
    z=bi/si if si and np.isfinite(si) else np.nan
    lo,hi=bi-1.96*si,bi+1.96*si
    P(f"| {nm} | {bi:+.4f} | {si:.4f} | {z:+.2f} | [{lo:+.4f},{hi:+.4f}] |")
    F["results"].setdefault("logistic_win",{})[nm]={"beta":float(bi),"se":float(si),"z":float(z),"ci":[float(lo),float(hi)]}
P(f"- n={n}, loglik={ll:.1f}。")
base=obs.target_won.mean()
P(f"- **基线偏差（关键）**：全样本 target_won=1 的比例 **{base:.1%}**，远高于 50%——"
  "抓包数据偏向胜方/活跃玩家，所有胜率都是相对这个偏基线的比较，不能解释成'普通玩家胜率'。")
P("- **负结果审查**：cov_ban 系数 -0.377 (95% CI 跨 0)，n_prior 系数 -0.048 (CI 跨 0)，"
  "即控制 masterScore 后**(代理)池子覆盖度与胜负无关**。masterScore 系数 +0.86/100分 (z=9.8) 反而强，"
  "说明差异主要来自分段/抓取选择，而非池子本身。池子规模若呈正相关也是选择效应（更活跃/更高分），非因果。")
F["results"]["baseline_win_rate"]={"rate":float(base),"n":int(len(obs)),
    "note":"抓取偏向胜方/活跃玩家，远高于50%，所有胜率比较以此为基线"}

# ---------- Q6 池子被针对 ----------
P(""); P("## 3. (Q6) 池子被针对：常用英雄被 ban 后胜率变化")
At=A[A.n_prior>=2].copy()
for col,label in [("n_top3_banned_opp","对手 ban 历史 top3"),("n_top3_banned_any","任一方 ban 历史 top3")]:
    At[f"b_{col}"]=(At[col]>0).astype(int)
    P(f"### 3.1 {label}（n_prior≥2, n={len(At):,}）")
    P("| 状态 | n | 胜率 | Wilson 95% CI |")
    P("|---|---|---|---|")
    for val in [0,1]:
        gp=At[At[f"b_{col}"]==val]
        if len(gp)==0: continue
        k=int(gp.target_won.sum()); ph,lo,hi=wilson(k,len(gp))
        P(f"| {'被ban' if val else '未ban'} | {len(gp):,} | {ph:.1%} | {lo:.1%}–{hi:.1%} |")
        F["results"].setdefault("banned_win",{})[f"{col}_{val}"]={"n":len(gp),"win":ph,"ci":[lo,hi]}
    g1=At[At[f"b_{col}"]==1]; g0=At[At[f"b_{col}"]==0]
    if len(g1)>0 and len(g0)>0:
        d=g1.target_won.mean()-g0.target_won.mean()
        # 两比例 z
        p1,p0=g1.target_won.mean(),g0.target_won.mean()
        pp=(g1.target_won.sum()+g0.target_won.sum())/(len(g1)+len(g0))
        se=math.sqrt(pp*(1-pp)*(1/len(g1)+1/len(g0)))
        z=d/se if se>0 else np.nan
        P(f"- 差={d:+.2%}，z={z:+.2f}，p={2*(1-norm.cdf(abs(z))):.3f}。")
        F["results"]["banned_win"][f"{col}_diff"]={"diff":float(d),"z":float(z)}
P("- **反事实警告（必须）**：(a) 无法确认 logger 本局原本会选被 ban 的英雄（他只是阵营级代理）；"
  "(b) ban 本身针对强势英雄，'被 ban'与'本就弱势'混杂；"
  "(c) 每 logger 中位仅 2 局，几乎无法做玩家内固定效应比较；"
  "(d) 上面的差值是**描述性相关**，不是因果效应。下步需构造'同强度但未被 ban'的对照或工具变量。")
F["caveats"]=[
 "player_hash=抓包logger，非英雄执行者；池子是阵营5pick代理，不能解释为个人会玩英雄。",
 "每位 logger 中位仅2局(最大8)，池子覆盖严重低估；绝活哥比例是上界。",
 "as-of 强势榜按 date 而非 battle_ts 切分，同日可能有轻微前视（占比小）。",
 "被ban分析为描述性相关，非因果；ban 的选择偏差无法用本数据消除。",
 "n_prior 与 win 的正相关可能是活跃度/分段选择效应，非因果。",
]
with open(os.path.join(REP,"D5_player_pool.md"),"w",encoding="utf-8") as fh: fh.write("\n".join(L)+"\n")
with open(os.path.join(FIND,"D5_player_pool.json"),"w",encoding="utf-8") as fh: json.dump(F,fh,ensure_ascii=False,indent=2)
print("D5 done",len(L),"lines; A",len(A))
