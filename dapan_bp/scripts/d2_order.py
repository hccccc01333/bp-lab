# -*- coding: utf-8 -*-
"""D2 Task 6: BP order template verification. Writes findings + report section."""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
from d2_common import *

L=[]
def p(*a): L.append(" ".join(str(x) for x in a))

d = load_peak()
g = game_frame(d)
p("样本：去重后 {} 局 × 20 手 = {} 行；时间窗 {} → {}（巅峰 {}–{} 分）".format(
    d.game_key.nunique(), len(d), g.date.min().date(), g.date.max().date(),
    int(g.masterScore.min()), int(g.masterScore.max())))

# template consistency
cols=['team','kind','order','phase']
tmpl = d.groupby('global_order').agg(
    team=('team', lambda s: s.mode().iloc[0]),
    kind=('kind', lambda s: s.mode().iloc[0]),
    order=('order', lambda s: s.mode().iloc[0]),
    phase=('phase', lambda s: s.mode().iloc[0]),
    n_variants_team=('team','nunique'), n_variants_kind=('kind','nunique'),
    n_variants_order=('order','nunique'), n_variants_phase=('phase','nunique'),
    n_games=('game_key','nunique'),
).reset_index()
p("\n== 每个 global_order 的 (team,kind,order,phase) 是否唯一 ==")
p(tmpl.to_string(index=False))
maxvar = tmpl[['n_variants_team','n_variants_kind','n_variants_order','n_variants_phase']].max().max()
p("最大变体数 = {}  → 顺序模板 {} ".format(maxvar, "完全固定" if maxvar==1 else "存在乱序"))

# per-game exact match to modal template
modal = tmpl.set_index('global_order')[cols]
d['matches'] = [tuple(r)==tuple(modal.loc[go]) for r,go in zip(d[cols].values, d.global_order.values)]
per_game = d.groupby('game_key')['matches'].all()
p("完全符合模板的局数：{} / {} = {:.4f}".format(per_game.sum(), len(per_game), per_game.mean()))

# phase slot counts
phase_cnt = d.groupby('game_key')['phase'].value_counts().unstack(fill_value=0)
p("\n每局各 phase 手数分布：")
for c in phase_cnt.columns:
    p(" ",c, dict(phase_cnt[c].value_counts().sort_index()))

p("\n== 真实顺序模板（global_order: team kind-order phase）==")
for _,r in tmpl.iterrows():
    p(" {:>2}: {:<4} {:<4}-{} {}".format(int(r.global_order), r.team, r.kind, int(r.order), r.phase))

p("\n== 谁先手 ==")
p(" ban1 首手 team:", d[d.global_order==0].team.mode().iloc[0],
  "| pick1 首手 team:", d[d.global_order==6].team.mode().iloc[0],
  "| ban2 首手 team:", d[d.global_order==12].team.mode().iloc[0],
  "| pick2 首手 team:", d[d.global_order==16].team.mode().iloc[0])
p(" 结构：ban1 3+3（蓝先）→ pick1 3+3（蓝先，第2手红先）→ ban2 2+2（红先）→ pick2 2+2（红先）")

# KPL reference: only has pick lists, no per-hand order -> state limitation
kpl = load_kpl()
p("\nKPL 对照：games.parquet 只有 picks_blue/red 列表（无逐手 global_order），无法验证 KPL 顺序模板；仅记录 ban_count 分布:", dict(kpl.ban_count.value_counts().sort_index()))

res = dict(
    task=6, sample_games=int(d.game_key.nunique()), sample_rows=int(len(d)),
    window=[str(g.date.min().date()), str(g.date.max().date())],
    master_score=[float(g.masterScore.min()),float(g.masterScore.max())],
    template_fixed=bool(maxvar==1), max_variants=int(maxvar),
    games_matching_template=int(per_game.sum()), match_rate=round(float(per_game.mean()),6),
    template=[dict(global_order=int(r.global_order),team=r.team,kind=r.kind,order=int(r.order),phase=r.phase) for _,r in tmpl.iterrows()],
    first_actor=dict(ban1=d[d.global_order==0].team.mode().iloc[0], pick1=d[d.global_order==6].team.mode().iloc[0],
                     ban2=d[d.global_order==12].team.mode().iloc[0], pick2=d[d.global_order==16].team.mode().iloc[0]),
    caveat="KPL games.parquet 无逐手顺序字段，无法直接对比；去重依据 (gameSvr,gameSeq,global_order)，149 局原含 2-3 个重复 20 手块（同一 game 多个 source_user 上报），去重后 2978 局。",
)
save_json(res, os.path.join(FIND,"D2_order.json"))
save_text(L, os.path.join(OUTD,"D2_order.txt"))
print("order done; match rate", res['match_rate'])
