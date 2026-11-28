# -*- coding: utf-8 -*-
"""Collect all D14 JSON results into one compact scratch digest for report writing."""
import json
B='D:/Projects/KPLBPagentRL/dapan_bp/findings/'
main=json.load(open(B+'D14_main.json',encoding='utf-8'))
boost=json.load(open(B+'D14_boost.json',encoding='utf-8'))
rob=json.load(open(B+'D14_robust.json',encoding='utf-8'))
tune=json.load(open(B+'D14_ranker_tune.json',encoding='utf-8'))
def fmt(ci): return f'{ci["mean"]*100:+.2f}pp[{ci["lo"]*100:+.2f},{ci["hi"]*100:+.2f}]'
print('=== META', main['meta'], rob['meta'])
print('\n=== TOPLINE')
for k in ['baseline_train_only_hot','model_base','oracle_bounds','strict_visibility']:
    print(k, main[k])
print('\n=== FEATURE VARIANTS (top1/top3, delta vs base)')
for k,v in main['feature_variants'].items():
    print(f'{k:20s}',v['metrics']['top1'],v['metrics']['top3'],
          fmt(v['delta_vs_base']['top1']),fmt(v['delta_vs_base']['top3']))
print('\n=== DAPAN INCREMENTAL',fmt(main['dapan_incremental_on_safe']['delta']['top1']),
      fmt(main['dapan_incremental_on_safe']['delta']['top3']))
print('\n=== ABLATION (delta = drop -> full gain)')
for k,v in main['ablation'].items():
    print(f'{k:16s}',v['metrics']['top1'],v['metrics']['top3'],
          'gain=',fmt(v['delta']['top1']),fmt(v['delta']['top3']))
print('\n=== MODEL COMPARISON')
for fs,v in main['model_comparison'].items():
    if not isinstance(v,dict): continue
    for kk,vv in v.items():
        if isinstance(vv,dict) and 'metrics' in vv:
            print(fs,kk,vv['metrics'],fmt(vv['delta_vs_lgb']['top1']),fmt(vv['delta_vs_lgb']['top3']))
print('\n=== RANKER')
for k,v in boost['ranker'].items():
    print(k,v['metrics'],fmt(v['delta_vs_lgb']['top1']),fmt(v['delta_vs_lgb']['top3']))
print('stage_specific', {k:(v['metrics'],fmt(v['delta_vs_lgb']['top1'])) for k,v in boost['stage_specific'].items()})
print('histgb', boost['histgb']['base']['metrics'], fmt(boost['histgb']['base']['delta_vs_lgb']['top1']),
      fmt(boost['histgb']['base']['delta_vs_lgb']['top3']))
print('\n=== ERROR DECOMP')
print(boost['error_decomp'])
print('\n=== ROBUST SUMMARY',rob['summary'])
print('robust splits:')
for k,v in rob.items():
    if k in ('meta','summary','lomo'): continue
    print(f'  {k:22s} ranker={v["ranker"]["top1"]}/{v["ranker"]["top3"]} lgb={v["lgb"]["top1"]}/{v["lgb"]["top3"]} hot={v["hot"]["top1"]}/{v["hot"]["top3"]} delta={fmt(v["delta_ranker_vs_lgb"]["top1"])} n={v["meta"]["test_dec"]}')
print('lomo:')
for m,v in rob['lomo'].items():
    print(f'  m{m:>2s} ranker={v["ranker"]["top1"]}/{v["ranker"]["top3"]} lgb={v["lgb"]["top1"]}/{v["lgb"]["top3"]} delta={fmt(v["delta"]["top1"])} n={v["meta"]["test_dec"]}')
print('\n=== TUNE best',tune['meta']['best'],tune['meta']['best_metrics'])
print('top tunes:')
for k,v in sorted(tune['sweep'].items(),key=lambda x:-x[1]['metrics']['top1'])[:8]:
    print(' ',k,v['metrics']['top1'],v['metrics']['top3'],fmt(v['delta_vs_ref']['top1']))
print('tune holdout keys',list(tune.get('holdout',{}).keys()))
