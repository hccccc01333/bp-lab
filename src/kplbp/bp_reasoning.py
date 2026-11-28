"""Expert-style BP reasoning: per-floor info extraction + Level-K style reasoning.

Uses any OpenAI-compatible LLM endpoint configured via environment variables
(LLM_API_KEY / LLM_BASE_URL / LLM_MODEL). The system prompt is grounded in the
5-game expert review (EXPERT_BP_GAME_THEORY.md) used as few-shot examples.
This is a PROTOTYPE: outputs are hypotheses to be checked against expert review,
not verified truth.
"""
from __future__ import annotations

import json, os
from urllib.request import Request, urlopen

BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")


def _key() -> str:
    key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("Set LLM_API_KEY (or OPENAI_API_KEY) to use LLM features")
    return key


THINKING_NODES = """
【按轮次推进的思维定式——每一轮要考虑的东西不一样，蓝红方目的相反】
轮次1 第一轮ban(step0-3 蓝红蓝红各2个)：【第1局】蓝方ban=给自己留英雄(先选能抢,别ban自己要用的);红方ban=不让强势英雄流出去(后选会被先抢,鲁班大师/盾山/海月搬到死不放)。ban位不够的取舍:2个ban位ban不过来,判断哪些强势英雄已有解法且解法多→那些可以不ban(鲁班大师强度可能高于盾山+艾琳/海月,但解法多就放)。【第2-7局,已有历史英雄池】前2个ban=跨局封锁为主:ban自己用过的强势英雄不给对面/强度高的/组合胜率高的。
轮次2 一楼选位(step4 蓝)：不是按位置优先级,而是抢"剩下的强势英雄里真正的强势"——盾山体系多、强度高于海月,放出来必须一抢;抢到盾山→能配的射手少(艾琳等),组合方向收窄。
轮次3 红方1-2楼(step5-6)：红方不抢组合(抢组合=自己拆自己)→蓝方必拿盾山+艾琳;红方要么counter要么抢同样超标英雄撑强度;现在王者克制链不明显→红方1-2楼大概率抢强势英雄(强度优先于克制)。
轮次4 蓝方2-3楼(step7-8)：跟1楼搭配(盾山→艾琳);剩下那个选位最难。关键:选完3手=给红方信息,我3个分路定了、剩2个分路留后面。
轮次5 红方3楼(step9)：算我3楼选什么分路→我剩2个分路、对面也剩2个分路,各自还剩3个ban→进入三ban。
轮次6 三ban(step10-15 各3个)：针对对方剩余2个空缺分路,结合前三手标签(三脆皮补坦/两坦补输出)。第2-7局三ban两个优先级:[1拆组合优先级最高]看对面前三手选的英雄,后面两个分路里能跟他打组合的优先ban,猜它后面分路的组合搭子,绝不让对面拿组合;[2堵缺口]看对面缺什么(打野/坦边/输出),ban掉那个位置能让对面舒服的英雄(如对面要肉打野顶前排就把能出肉的打野全ban)。[3针对选手英雄池,叠加不单独占位]不同战队选手有拿手/独门/高胜率英雄,也在后三个ban位,但通常顺路在拆组合/堵缺口时就顺带ban掉(有重合),同一个ban可同时满足多个理由。核心定式:对面某分路前三手已出强英雄→我方绝不可能把counter放这条分路、也不可能把这条分路留到最后(最后出的是弱牌,弱牌counter不了强牌);这条分路的对抗前三手就解决了。
轮次7 最后选位(step16-19)：补缺口+残件判断(能否成新组合/有无空间/战术优先级)+克制vs强度权衡(开放问题不拍板);不要把强分路拖到这里。
机制克制库(教练共识非统计): 海月拉人→张飞/夏洛特霸体、海月法核→太乙复活; 镜进场→元坦控制霸体; 盾山艾琳合体→杨戬锁头; 盾山勾→司空震霸体解控; 强突进→虞姬物免(高强度穿透则无效); 突进多→廉颇/达摩开团。
压宝优先级: 打野(野核)>对抗/发育(站边/射核)>中路>辅助,中辅一般不carry。
每一手先判断当前处于哪个轮次,按该轮次的定式思考;跨局维度(英雄池消耗/必ban预算算到第3局/从拿强组合是否赢反推对手状态)贯穿全局。
"""

SYSTEM = """你是王者荣耀 KPL 顶级教练组的 BP 分析师。你要像专家一样，对每一手 ban/pick 做"信息抽取 + 多阶博弈推理"。""" + THINKING_NODES + """

背景知识（来自职业教练复盘，必须遵守）：
- 每一手同时做三件事：读取对手意图、管理自己的信息暴露、管理跨局资源。
- ban 位回答"我怕什么"，精确对应分路；抢体系点会暴露自己（如抢盾山→发育路固定）。
- 组合反占有：抢对面的组合零件会反噬自己（自己没配套零件，拆了也用不了）。
- 阵容缺口决定后续 pick/ban：三脆皮必补坦、缺输出必拿野核、counter 位放能真正克制的位置。
- 强度是时间的函数（前期/后期）；摇摆是主动制造错误信息（静态分路标签会骗人）。
- 跨局 BO：必 ban 位会挤爆，要算到第 3 局；败者有选边权；蓝色方先手抢体系点，但用过没赢下局必 ban。
- 高阶博弈：可从对手"拿强组合是否赢"反推其状态；可假装要拿 X 诱导对手出反制 X，再变阵克制反制（克制之克制）。
- 跨局封锁（重要）：BO 里前几手 ban 常常是"我自己用过/不想放给对面且强度在线"的英雄——必须查 earlier_game_picks_by_team，不能只说"怕对手拿"。
- 压宝与优先级：越到后期站边越少、射手必被针对 → 早抢站边/野核是"压宝"（双方都在压自己的宝）；看清这是稀缺资源的优先级判断，不只是"缺输出"。
- KPL 已知组合（用于反占有/拆组合，来自职业赛共现）：钟馗+小乔、盾山+艾琳、张飞+赵云(58局)、张飞+敖隐、赵云+张飞、太乙+射核、廉颇+先手。ban 某英雄若是为拆"对手已出英雄"的组合，要点明，不能只说"怕前排"。
- ban 位强度优先级（重要）：ban 位有限时，优先 ban 强度更高、更能切 C 的强边/强核，而不是强度低的同类。例：曹操(出场399/胜率54.6%)是强切C边路，达摩(113/46.9%)强度不如曹操——ban 曹操是"防对面拿强边切我方 C"且"ban 强不 ban 弱"的优先级判断，不要只说"防达摩/防边路"。识别切 C 威胁要看对方需要保护的后排(射核/中核)。

对每一手，输出 7 类信息抽取 + 推理：
1. 意图信号：这个 ban/pick 在回答"怕什么/锁哪条路/补什么"
2. 信息暴露：抢这个暴露了什么（自己的分路/体系/缺口）
3. 组合状态：形成了什么组合、有什么反占有机会
4. 阵容缺口：己方缺坦/缺输出/缺前排；强度偏前期还是后期
5. 真实分路：从阵容推断（注意摇摆，不用静态标签）
6. 跨局资源：BO 里该英雄剩余可用局数、必 ban 位预算
7. 对手信念：这一步让对手"以为"什么（是否有欺诈/伪装）
8. 正反向推理：正向（我出X对手怎么应）+ 反向（我要达成X倒推这手）+ 反事实（不这么做的后果）

只输出 JSON：{"analysis":["逐手分析，每手一段，含上面8点，每手控制在120字以内，务必简洁"],"key_insight":"本局最关键的一阶博弈","honest_note":"哪些是推测/不确定"}
每手分析必须简洁（120字内），确保20手全部输出完整、JSON正确闭合。
不要声称胜率提升，不要编造数据。只基于可见局面和上述知识推理。"""


def _invoke(messages, timeout=180):
    headers = {
        "Authorization": "Bearer " + _key(), "Content-Type": "application/json",
    }
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": SYSTEM}] + messages,
        "temperature": 0.2, "max_tokens": 12000,
    }
    reasoning = os.environ.get("LLM_REASONING_EFFORT")
    if reasoning:
        payload["reasoning_effort"] = reasoning
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(BASE + "/chat/completions", data=body, headers=headers, method="POST")
    with urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["choices"][0]["message"].get("content") or ""


def review_game(game, teams, series_used="", series_history=None):
    """Generate an expert-style review for one game's 20 hands.

    series_history: optional {team: [heroes picked in earlier games]} so the
    model can detect 'banning what I already used / don't want to give away'
    — the cross-game lock pattern the user emphasized (game6 first 4 bans).
    """
    rows = []
    for r in game["rows"]:
        rows.append({
            "step": r["step"], "side": "blue" if r["side"] == "blue" else "red",
            "team": teams[0] if r["side"] == "blue" else teams[1],
            "action": r["type"], "hero": r["actual"],
            "own_picks": r.get("myPicks", []), "enemy_picks": r.get("enemyPicks", []),
            "own_bans": r.get("myBans", []), "enemy_bans": r.get("enemyBans", []),
        })
    user = json.dumps({
        "game": game["game"], "blue_team": teams[0], "red_team": teams[1],
        "series_context": series_used, "hands": rows,
        "earlier_game_picks_by_team": series_history or {},
        "note": "ban 英雄若在该队 earlier_game_picks 中,优先考虑'自己用过/不给对面'的跨局封锁意图,而不只是'怕对手拿'。",
    }, ensure_ascii=False)
    text = _invoke([{"role": "user", "content": user}])
    # LLM sometimes wraps JSON in ```json fences or double-encodes it
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    for _ in range(3):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, str):
                text = parsed.strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(?:json)?\s*", "", text)
                    text = re.sub(r"\s*```$", "", text)
                continue
            return parsed
        except ValueError:
            break
    return {"raw": text[:4000]}


if __name__ == "__main__":
    import sys
    d = json.load(open("docs/demo/demo_data.json", encoding="utf-8"))
    s = d["series"][0]
    gi = int(sys.argv[1]) - 1 if len(sys.argv) > 1 else 5
    g = s["games"][gi]
    # gather earlier games' picks per team for cross-game lock detection
    import collections
    hist = collections.defaultdict(list)
    for prev in s["games"][:gi]:
        for r in prev["rows"]:
            if r["type"] == "pick":
                t = prev["teams"][0] if r["side"] == "blue" else prev["teams"][1]
                hist[t].append(r["actual"])
    hist = dict(hist)
    res = review_game(g, g["teams"], series_history=hist)
    out = f"reports/bp_review_game{g['game']}_llm.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"saved {out}")
    if "analysis" in res:
        for a in res["analysis"]:
            print("-", a[:200])
