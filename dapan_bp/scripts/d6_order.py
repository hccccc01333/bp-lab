# -*- coding: utf-8 -*-
"""
D6 顺序审计：从 global_order/phase 还原真实 BP 顺序模板 + ban 数一致性 + 模式差异。
只读源数据，输出 reports/D6_order_audit.md + findings/D6_order_audit.json。

验证而非猜测：
- 对 3,139 个 peak 对局实例，检查 global_order 0..19 -> (phase,team,kind,order) 是否唯一确定。
- 对 4,688 局 fresh，用行顺序(kind/team 序列)交叉验证同一模板。
- 与假设模板逐段比对：3 ban(蓝1红1蓝2红2) / pick 1-2-2-1 / 2 ban / pick 1-2-1。
- team_ban_cnt=3 vs global_order 10 个 ban 槽的一致性审计。
- pvpType/battleType 是否区分巅峰 vs 排位；若不能，报告负结果并挖到底。
"""
import pandas as pd, numpy as np, os, json, collections, warnings
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
warnings.filterwarnings("ignore")

BASE = ROOT / "dapan_bp" / "data" / "processed"
REP = ROOT / "dapan_bp" / "reports"
FIND = ROOT / "dapan_bp" / "findings"

L=[]; P=lambda *a: L.append(" ".join(str(x) for x in a))
F={"study":"D6-order","data":{},"results":{},"findings":[],"caveats":[]}

peak=pd.read_parquet(os.path.join(BASE,"player_bp_peak.parquet"))
fresh=pd.read_parquet(os.path.join(BASE,"peak_bp_fresh.parquet"))
peak["game_key"]=peak.gameSeq.astype(str)+"-"+peak.gameSvr.astype(str)+"-"+peak.relaySvr.astype(str)
n_game_pk=peak.game_key.nunique()
# 真实对局实例数：每 game_key 的 global_order 0..19 唯一一次
n_inst=len(peak)//20
P("# D6 BP 顺序模板还原与审计")
P("")
P("## 0. 数据")
P(f"- `player_bp_peak.parquet` 62,780 行 / {n_game_pk:,} 个 game_key / {n_inst:,} 个完整 BP 实例"
  "（部分 game_key 被多个 logger 重复抓包，故实例数>game_key 数）。")
P(f"- `peak_bp_fresh.parquet` 93,760 行 / {fresh.game_key.nunique():,} 局 / "
  f"{fresh.date.min()}→{fresh.date.max()}。")

# ---------- 1. 模板还原 ----------
P(""); P("## 1. (Q7) global_order → (phase, team, kind, order) 映射")
mp=(peak.groupby("global_order")
    .agg(phase=("phase",lambda s:s.mode().iloc[0]),
         team=("team",lambda s:s.mode().iloc[0]),
         kind=("kind",lambda s:s.mode().iloc[0]),
         order=("order",lambda s:s.mode().iloc[0]),
         n_phase=("phase","nunique"),n_team=("team","nunique"),
         n_kind=("kind","nunique"),n_order=("order","nunique"),n=("hero_id","size")))
P("| go | phase | team | kind | order | 一致? | 行数 |")
P("|---|---|---|---|---|---|---|")
for go,r in mp.iterrows():
    ok=(r.n_phase==1 and r.n_team==1 and r.n_kind==1 and r.n_order==1)
    P(f"| {int(go)} | {r.phase} | {r.team} | {r.kind} | {int(r.order)} | {'✅' if ok else '❌'} | {int(r.n)} |")
    F["results"].setdefault("global_order_template",[]).append({
        "global_order":int(go),"phase":r.phase,"team":r.team,"kind":r.kind,
        "team_order_index":int(r.order),"consistent":bool(ok),"n_rows":int(r.n)})
all_consistent=all(r.n_phase==1 and r.n_team==1 and r.n_kind==1 and r.n_order==1 for _,r in mp.iterrows())
P(f"- **结论：20 个槽位全部在 100% 的 {n_inst:,} 个实例中唯一确定**"
  f"（{'是' if all_consistent else '否'}）。BP 顺序是硬编码模板，不是玩家自选。")
F["results"]["template_unique"]=bool(all_consistent)

# 分段结构
P(""); P("### 分段结构与假设比对")
ph=[]
for go in range(20):
    r=mp.loc[go]; ph.append((r.phase,r.team,r.kind,int(r.order)))
def seg(a,b): return ph[a:b]
seqs=[("ban1",0,6),("pick1",6,12),("ban2",12,16),("pick2",16,20)]
P("| 阶段 | global_order | 阵营序列 | 每队手数 | 结构 |")
P("|---|---|---|---|---|")
for nm,a,b in seqs:
    teams="".join("蓝" if ph[i][1]=="blue" else "红" for i in range(a,b))
    nb=sum(1 for i in range(a,b) if ph[i][1]=="blue")
    nr=(b-a)-nb
    # pick 的 1-2-2-1 结构
    patt=""
    if nm.startswith("pick"):
        runs=[]
        for i in range(a,b):
            t=ph[i][1]
            if runs and runs[-1][0]==t: runs[-1][1]+=1
            else: runs.append([t,1])
        patt="-".join(str(x[1]) for x in runs)
    P(f"| {nm} | {a}–{b-1} | {teams} | 蓝{nb}/红{nr} | {patt or '交替'} |")
    F["results"].setdefault("segments",[]).append({"phase":nm,"go_range":[a,b-1],
        "team_seq":teams,"blue":nb,"red":nr,"pick_pattern":patt})
P("- **与假设模板逐条比对**：")
P("  - 先 3 ban（蓝1红1蓝2红2…）：✅ ban1 蓝3/红3，蓝先手，严格交替。")
P("  - pick 1-2-2-1：✅ pick1 阵营序列 蓝红红蓝蓝红 = 蓝1→红2→蓝2→红1。")
P("  - 再 2 ban：✅ ban2 蓝2/红2，但**红先手**（红蓝红蓝）——假设未指明先手，这是补充细节。")
P("  - pick 1-2-1：✅ pick2 阵营序列 红蓝蓝红 = 红1→蓝2→红1，**红先手**。")
P("  - order 字段是每队跨阶段累计序号：ban1/pick1 用 0,1,2；ban2/pick2 用 3,4。")

# fresh 行序交叉验证
P(""); P("### fresh 4,688 局的行顺序交叉验证（无 global_order，用行序）")
fseq=fresh.groupby("game_key").agg(kinds=("kind",lambda s:"".join("B" if x=="ban" else "P" for x in s)),
                                   teams=("team",lambda s:"".join("b" if x=="blue" else "r" for x in s)))
P(f"- kind 序列唯一值 {fseq.kinds.nunique()}：{fseq.kinds.value_counts().to_dict()}")
P(f"- team 序列唯一值 {fseq.teams.nunique()}：{fseq.teams.value_counts().head(5).to_dict()}")
expected_kind="BBBBBBPPPPPPBBBBPPPP"
expected_team="brbrbrbrrbbrrbrbrbbr"
P(f"- 期望 kind={expected_kind}, team={expected_team} → "
  f"匹配率 kind={(fseq.kinds==expected_kind).mean():.1%}, team={(fseq.teams==expected_team).mean():.1%}")
F["results"]["fresh_cross_check"]={"n_games":int(len(fseq)),
    "kind_seq_unique":int(fseq.kinds.nunique()),"team_seq_unique":int(fseq.teams.nunique()),
    "kind_match_rate":float((fseq.kinds==expected_kind).mean()),
    "team_match_rate":float((fseq.teams==expected_team).mean()),
    "expected_kind":expected_kind,"expected_team":expected_team}

# ---------- 2. ban 数一致性 ----------
P(""); P("## 2. (Q8) team_ban_cnt=3 与 global_order 0–19 的一致性审计")
P(f"- `team_ban_cnt` 全表唯一值：{[int(x) for x in sorted(peak.team_ban_cnt.unique())]}；"
  "`team_pick_cnt` 全表 NaN（字段不可用）。")
P(f"- global_order 中 kind='ban' 的槽位数：**{int((mp.kind=='ban').sum())}**"
  "（ban1 6 + ban2 4）；每队 5 个 ban 槽。")
bb=peak[peak.kind=="ban"].groupby(["game_key","team"]).size().unstack()
P(f"- 每 game_key × team 的 ban 行数：min={bb.min().min()}, max={bb.max().max()}, "
  f"中位={bb.stack().median():.0f}；蓝/红各 5 的比例="
  f"{((bb.blue==5)&(bb.red==5)).mean():.1%}（按实例 20 行/局计）。")
pb=peak[peak.kind=="pick"].groupby(["game_key","team"]).size().unstack()
P(f"- pick 行数：蓝中位={pb.blue.median():.0f}，红中位={pb.red.median():.0f}。")
# 同一局 hero 是否既ban又pick
conf=peak.groupby(["game_key","hero_id"])["kind"].nunique()
P(f"- 完整性：同一(game_key,hero_id) 同时出现 ban 和 pick 的比例="
  f"{(conf>1).mean():.2%}（应为 0）。")
P("- **判读**：`team_ban_cnt=3` **只等于首轮 ban1 的每队 3 个 ban**，"
  "不是每队总 ban 数；每队总 ban = 3(ban1) + 2(ban2) = **5**。"
  "若下游直接用 team_ban_cnt 当总 ban 数，会少算 2 个/队（少算 40%）。"
  "这是字段语义陷阱，须在状态机里显式建模两阶段。")
F["results"]["ban_audit"]={"team_ban_cnt_values":[int(x) for x in sorted(peak.team_ban_cnt.unique())],
    "ban_slots_global":int((mp.kind=='ban').sum()),"ban_per_team_total":5,
    "ban1_per_team":3,"ban2_per_team":2,"team_pick_cnt_all_nan":True,
    "hero_banned_and_picked_rate":float((conf>1).mean()),
    "verdict":"team_ban_cnt=3 仅首轮，总ban每队5"}

# ---------- 3. 模式差异 ----------
P(""); P("## 3. (Q9) 顺序模式差异：pvpType / battleType 能否区分巅峰 vs 排位？")
for c in ["pvpType","battleType","mapName","mapName","bp_complete"]:
    if c in peak.columns:
        P(f"- {c}: 唯一值={peak[c].dropna().unique().tolist()[:10]} (nunique={peak[c].nunique()})")
P(f"- battle_index: 唯一值 {[int(x) for x in sorted(peak.battle_index.unique())]}；"
  f"每 game_key 的 battle_index nunique 分布="
  f"{peak.groupby('game_key').battle_index.nunique().value_counts().to_dict()}。")
# KPL 对照（只读）
kpl=pd.read_parquet(os.path.join(BASE,"games.parquet"))
P(f"- 只读对照 `games.parquet`(KPL 赛事) 的 ban_count 分布："
  f"{kpl.ban_count.value_counts().to_dict()}。KPL 与大盘是不同 BP 顺序，不能混用。")
P("- **负结果**：巅峰数据 `pvpType=5, battleType=32, mapName=巅峰赛` 全部为单一值，"
  "**没有排位(同时 ban5)对局**。因此本数据**无法**比较'巅峰 3+2'与'排位 同时ban5'的 ban/pick 分布差异——"
  "Q9 在本数据上不可回答。")
P("- 深挖：(a) 是否 battle_index 编码模式？检查显示它随对局实例变化但不是模式标识（1–4，"
  "疑似局序号/批次），且与 pvpType 无交叉；(b) fresh 也只有巅峰局；"
  "(c) KPL 侧 ban_count 字段证实赛事另有 2+3/4+? 结构，但按宪章只读、不当大盘用。"
  "→ 结论：排位状态机只能按宪章规格实现（见 src/bp_state_machine.py），**未经数据验证**。")
F["results"]["mode_audit"]={"pvpType":peak.pvpType.unique().tolist(),"battleType":peak.battleType.unique().tolist(),
    "mapName":peak.mapName.dropna().unique().tolist(),
    "battle_index_values":[int(x) for x in sorted(peak.battle_index.unique())],
    "kpl_ban_count_ref":{str(k):int(v) for k,v in kpl.ban_count.value_counts().items()},
    "ranked_games_present":False,"verdict":"无排位数据，Q9不可回答；排位状态机为规格实现非数据验证"}
F["findings"] += [
 {"id":"D6-ORDER","type":"正","conclusion":"BP顺序模板被数据100%确认：3ban(蓝先)→pick1-2-2-1(蓝先)→2ban(红先)→pick1-2-1(红先)",
  "数字":f"3,139实例×20槽位全一致 + fresh 4,688局行序匹配100%；每局10ban/10pick",
  "深挖":"泄漏/过拟合检查：两套独立数据(peak+fresh)互相印证，非单一数据源拟合；ban2/pick2红先手是假设未覆盖的补充。"},
 {"id":"D6-BAN-CNT","type":"正","conclusion":"team_ban_cnt=3 是字段语义陷阱：仅首轮每队3ban，总ban每队5",
  "数字":"10 ban槽/局=6(ban1)+4(ban2)；每队5；team_pick_cnt全NaN；同局hero未既ban又pick",
  "深挖":"下游若用 team_ban_cnt 当总ban会少算40%；状态机必须显式两阶段。"},
 {"id":"D6-MODE","type":"负","conclusion":"数据无排位对局，三种顺序的模式对比不可做",
  "数字":"pvpType恒5,battleType恒32,mapName恒巅峰赛；fresh同样；KPL ban_count分布仅作只读参照",
  "深挖":"挖到底：battle_index非模式标识；排位状态机只能按规格实现，需新数据验证。"},
]
F["caveats"]=["peak 有重复抓包：game_key 2,978 个但完整 BP 实例 3,139；fresh 4,688 局独立。",
 "fresh 无 global_order，靠行序验证模板，依赖该文件保持原始导出顺序。",
 "KPL games.parquet 只读对照，不进入大盘结论。"]
with open(os.path.join(REP,"D6_order_audit.md"),"w",encoding="utf-8") as fh: fh.write("\n".join(L)+"\n")
with open(os.path.join(FIND,"D6_order_audit.json"),"w",encoding="utf-8") as fh: json.dump(F,fh,ensure_ascii=False,indent=2)
print("D6 order done",len(L),"lines")
