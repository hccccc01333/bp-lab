"""Leave-one-game-out: for each hand of game6, retrieve similar hands from
games 1-5 and see whether the retrieved coach intents are topically aligned
with game6's ground-truth intent (keyword overlap as a crude proxy).
"""
import json, re, sys
sys.path.insert(0, "scripts")
from coach_retrieval import retrieve, LIB

# ground truth for game6 (short keyword sets)
GT = {
 0:{"自己用过","不想放","强度"}, 1:{"放出去","胜率","不想放"}, 2:{"辅助","不想放"},
 3:{"自己用过","不想放","强度"}, 4:{"站边","优先级","压宝"}, 5:{"野核","压宝","打野"},
 6:{"宝","后期核"}, 7:{"自保","核","敖隐"}, 8:{"赵云"}, 9:{"阵地","法师","长手"},
 10:{"切C","防","切"}, 11:{"辅助","ban"}, 12:{"视野","打团"},
 13:{"切C","强边","强度","ban"}, 14:{"组合","张飞","赵云"}, 15:{"坦","顶","切"},
 16:{"突进"}, 17:{"前排","开团"}, 18:{"中路","控场"}, 19:{"保护"},
}

def kw_hit(text, kws):
    return sum(1 for k in kws if k in text)

rows=[c for c in LIB if c["game"]==6]
print(f"game6 hands: {len(rows)}")
tot=0; hit_any=0; scores=[]
for c in sorted(rows,key=lambda x:x["step"]):
    st=c["step"]; gt=GT.get(st,set())
    results=retrieve(c, exclude_game=6, topk=5)
    # combine intents of top-5
    combined=" ".join(r[4] for r in results)
    n=kw_hit(combined, gt)
    tot+=len(gt); hit_any+=1 if n>0 else 0; scores.append((st,c["hero"],n,len(gt),results[0][4][:40]))
print(f"hands with >=1 keyword hit in retrieved intents: {hit_any}/{len(rows)}")
print(f"keyword recall: {sum(s[2] for s in scores)}/{tot}")
print("\nper hand (step, hero, hits, top1 retrieved intent):")
for st,hero,n,d,t1 in scores:
    print(f"  {st:2d} {hero:8s} {n}/{d}  <- {t1}")
