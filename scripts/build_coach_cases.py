"""Build structured coach-intent case library from the 6 reviewed games.

Each case = one BP hand with the coach's intent (ground truth from user review).
This becomes the retrieval-augmented 'training data': at decision time, find the
most similar historical hands and feed their intents as few-shot evidence.

Source: EXPERT_BP_GAME_THEORY.md (user's 6-game review) + game6 second correction.
"""
import json, glob

BASE = "D:/AI数据分析/项目作品集/02-KPL实时胜率预测系统"
d = json.load(open("docs/demo/demo_data.json", encoding="utf-8"))

# Coach intent ground truth keyed by (game, step). Sourced from user's reviews.
INTENT = {
 # game1: 六层机制
 (1,0):"ban钟馗:怕对手体系点/强控",(1,1):"ban鲁班大师:不放体系点给蓝方",
 (1,2):"ban敖隐:针对红方发育路",(1,3):"ban海月:不放强势中路",
 (1,4):"pick盾山:抢体系点,暴露发育路(艾琳/鲁班7号)",(1,5):"pick沈梦溪",
 (1,7):"pick马超实为打野:摇摆伪装,狂铁才是上单",(1,8):"pick艾琳:盾山配套",
 (1,9):"pick项羽:防蓝方摇摆上单",
 # game2: 对手状态判断 + 跨局ban锁定
 (2,0):"ban盾山:用过没赢下局必ban(蓝色方悖论)",(2,1):"ban鲁班大师:不放体系点",
 (2,2):"ban敖隐:继续针对发育路",(2,3):"ban曹操:放海月赌LGD状态差(从第1局强组合没赢反推)",
 (2,4):"pick海月:放出来必拿,中路强度最高",(2,5):"pick张飞:大招霸体防海月拉",
 (2,6):"pick夏洛特:大招霸体反制海月",(2,7):"pick少司缘+戈娅:补发育路组合撑强度",
 (2,9):"pick莱西奥:守约用掉,只能拿有自保的后期核",
 (2,16):"pick武则天:中路留最后(安琪拉怕位移多)",(2,17):"pick镜+项羽:三脆皮后补坦野+前排",
 # game3: 意图欺诈(四阶博弈)
 (3,0):"ban敖隐:蓝色方三局都不放敖隐,不给对面",(3,1):"ban鲁班大师:不放体系点",
 (3,2):"ban沈梦溪:用过强势点不给",(3,3):"ban盾山",
 (3,4):"pick关羽:诱饵!假装要拿海月,让对手前两手去反制",
 (3,5):"pick太乙真人:LGD中计,复活防海月",(3,6):"pick武则天:对位海月(中计)",
 (3,7):"pick苏烈:变阵,克制对手的反海月",(3,8):"pick苍:变阵克制之克制",
 (3,9):"pick夏洛特:既防海月又有强度",(3,11):"ban守约:防突进保苍",
 (3,16):"pick孙权:后期核",(3,17):"pick安琪拉:小乔配钟馗不单出,只能安琪拉",
 (3,18):"pick赵云:补坦度切C",(3,19):"pick元坦:缺前排,坦边被ban光只剩元坦",
 # game4: ban位转向暴露意图 + 将计就计
 (4,0):"ban赵云:自己用过",(4,1):"ban鲁班大师",
 (4,2):"ban关羽:自己克制,说明锁定盾山艾琳",(4,3):"ban海月:给你盾山艾琳,我备好乔奎",
 (4,4):"pick盾山:保护组合",(4,5):"pick小乔:乔奎打盾山艾琳",(4,6):"pick敖隐",
 (4,7):"pick不知火舞",(4,8):"pick艾琳:盾山艾琳组合",(4,9):"pick钟馗:乔奎配套",
 (4,16):"pick影:切盾山艾琳",(4,17):"pick铠:大招开团出肉前排",
 (4,18):"pick司空震:霸体解控被勾也能活,后期核",(4,19):"pick杨戬:锁头专打合体",
 # game5: 体系切换 + 楼层优先级 + 三ban发育路
 (5,0):"ban海月:自己用过,2:2不能放强势点",(5,1):"ban鲁班大师",
 (5,2):"ban少司缘",(5,3):"ban关羽:克乔奎所以ban",
 (5,4):"pick曹操",(5,5):"pick小乔:乔奎信号",(5,6):"pick狂铁:对抗路肉少,先抢",
 (5,7):"pick沈梦溪",(5,8):"pick苏烈:强突进反制",
 (5,9):"pick镜:打野必须二三楼锁(己方前三楼强度不够)",
 (5,11):"ban敖隐:三ban发育路,压到底",(5,13):"ban戈娅:三ban发育路",
 (5,15):"ban公孙离:三ban发育路",(5,16):"pick虞姬:被逼绝境(物理免伤无效)",
 (5,17):"pick百里守约:后期核",(5,18):"pick夏侯惇:坦野",
 (5,19):"pick钟馗:小乔必配,但没人保虞姬",
 # game6: 跨局封锁 + 压宝 + 组合封锁（用户两次纠正）
 (6,0):"ban海月:自己用过不想放,强度在线",(6,1):"ban鲁班大师:放出去胜率高",
 (6,2):"ban少司缘:不错辅助不想放,自己用过",(6,3):"ban关羽:自己用过不想放,强度在线",
 (6,4):"pick司空震:抢站边(越后期越少)+压宝",(6,5):"pick裴擒虎:抢野核压宝打野",
 (6,6):"pick敖隐:宝(后期核)",(6,7):"pick苍:打敖隐,有自保的核",(6,8):"pick赵云",
 (6,9):"pick女娲:补阵地长手法师",(6,10):"ban火舞:防对面强行切C",
 (6,11):"ban太乙:对面辅助就剩这些,不ban不行",(6,12):"ban空空儿:能探视野打团强",
 (6,13):"ban曹操:防对面拿强边切C,曹操(54.6%)强度>达摩(46.9%),ban强不ban弱",
 (6,14):"ban张飞:拆张飞+赵云组合(58局)",(6,15):"ban蒙恬:坦度顶双核也能切",
 (6,16):"pick达摩:突进",(6,17):"pick廉颇:补前排开团",(6,18):"pick王维:中路控场(同女娲)",
 (6,19):"pick牛魔:保护",
}

cases=[]
for s in d["series"]:
    if s["match_id"] != "2026110101":  # only the series the user actually reviewed
        continue
    for g in s["games"]:
        for r in g["rows"]:
            key=(g["game"], r["step"])
            if key not in INTENT:
                continue
            cases.append({
                "game":g["game"],"step":r["step"],"match_id":s["match_id"],
                "side":r["side"],"action":r["type"],"hero":r["actual"],
                "own_picks":r.get("myPicks",[]),"enemy_picks":r.get("enemyPicks",[]),
                "own_bans":r.get("myBans",[]),"enemy_bans":r.get("enemyBans",[]),
                "intent":INTENT[key],
            })
json.dump(cases, open("data/processed/coach_cases.json","w",encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"built {len(cases)} coach cases from 6 games")
from collections import Counter
print("per game:", dict(sorted(Counter(c["game"] for c in cases).items())))
