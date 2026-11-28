# -*- coding: utf-8 -*-
"""D7 exploration 3: reconstruct cpr.game_key from raw JSON / peak fields; hash+score join.
READ-ONLY on all source data. stdout only."""
import hashlib, json, os, glob
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = os.path.join(ROOT, "dapan_bp", "data", "processed")
EXT = os.path.join(ROOT, "data", "external", "camp_player")
peak = pd.read_parquet(os.path.join(BASE, "player_bp_peak.parquet"))
cpr = pd.read_parquet(os.path.join(ROOT, "data", "processed", "camp_player_roles.parquet"))

print("=" * 80)
print("### RAW battle_detail JSON structure (one file)")
files = glob.glob(os.path.join(EXT, "*", "battle_detail_*.json"))
print("n detail files:", len(files))
fp = files[0]
print("file:", os.path.relpath(fp, ROOT), "size:", os.path.getsize(fp))
pl = json.load(open(fp, encoding="utf-8"))
d = pl.get("data") or {}
b = d.get("battle") or {}
print("top keys:", list(pl.keys()), "data keys:", list(d.keys()))
print("battle keys:", list(b.keys()))
for k in ["dtEventTime", "startTime", "mapName", "gameSeq", "gameSvrId", "gameSvr", "relaySvrId", "relaySvr", "battleType", "gameResult"]:
    print(f"  battle.{k} = {repr(b.get(k))!r}")
for tk in ["redTeam", "blueTeam"]:
    t = d.get(tk) or {}
    print(f"  {tk} keys:", list(t.keys()))
    print(f"  {tk} pick count:", len(t.get("pickHeros") or []), "ban count:", len(t.get("banHeros") or []))
    print(f"  {tk} pick hero ids:", [x.get("heroId") for x in (t.get("pickHeros") or [])])
    print(f"  {tk} ban hero ids:", [x.get("heroId") for x in (t.get("banHeros") or [])])

allh = []
for tk in ["redTeam", "blueTeam"]:
    t = d.get(tk) or {}
    allh += [int(x.get("heroId") or 0) for x in (t.get("pickHeros") or [])]
    allh += [int(x.get("heroId") or 0) for x in (t.get("banHeros") or [])]
raw = f"{b.get('dtEventTime','')}|{b.get('startTime','')}|{b.get('mapName','')}|{sorted(allh)}"
gk = hashlib.sha1(raw.encode()).hexdigest()[:16]
print("reconstructed game_key:", gk, "in cpr?", gk in set(cpr.game_key))

print("\n" + "=" * 80)
print("### Can peak reproduce that raw_key?")
btt = str(b.get("dtEventTime", ""))
stt = str(b.get("startTime", ""))
mn = str(b.get("mapName", ""))
print("raw dtEventTime:", repr(btt), " startTime:", repr(stt), " mapName:", repr(mn))
sub = peak[peak.battle_time_text.astype(str) == btt]
print("peak rows with same battle_time_text:", len(sub), "games:", sub.battle_ts.nunique())
print("peak mapName sample:", peak.mapName.dropna().astype(str).value_counts().head(5).to_dict())
if len(sub):
    ts = sub.battle_ts.iloc[0]
    g = peak[peak.battle_ts == ts]
    heroes = sorted(int(x) for x in g.hero_id.dropna().tolist())
    print("peak heroes for game:", heroes)
    print("equal to raw sorted heroes?", heroes == sorted(allh))
    cands = {
        "battle_ts": str(int(g.battle_ts.iloc[0])),
        "dtEventTime": str(g.dtEventTime.iloc[0]),
        "battle_index": str(g.battle_index.iloc[0]),
        "gametime": str(g.gametime.iloc[0]),
        "battle_time_text": str(g.battle_time_text.iloc[0]),
        "battle_time": str(g.battle_time.iloc[0]),
    }
    for k, v in cands.items():
        rk = f"{btt}|{v}|{mn}|{heroes}"
        gg = hashlib.sha1(rk.encode()).hexdigest()[:16]
        print(f"  startTime<-{k}={v!r}: gk={gg} match={gg==gk}")

print("\n" + "=" * 80)
print("### hash + master_score + date join peak -> cpr")
p = peak.dropna(subset=["player_hash", "masterScore"]).copy()
p["date"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%d")
c = cpr.dropna(subset=["player_hash", "master_score"]).copy()
cpr_key = c.groupby(["player_hash", "master_score", "event_time"]).game_key.nunique()
print("cpr (hash,score,event_time) -> #gamekey:", cpr_key.value_counts().sort_index().to_dict())
# exact triple join (event_time is 'MM-DD HH:MM')
p["et"] = pd.to_datetime(p.battle_ts, unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.strftime("%m-%d %H:%M")
m = p[["battle_ts", "player_hash", "masterScore", "et", "date"]].drop_duplicates().merge(
    c[["player_hash", "master_score", "event_time", "game_key", "team", "won"]],
    left_on=["player_hash", "masterScore", "et"],
    right_on=["player_hash", "master_score", "event_time"], how="inner")
print("exact (hash,score,minute) join rows:", len(m), "unique peak games:", m.battle_ts.nunique(),
      "unique cpr games:", m.game_key.nunique())
mm = m.groupby("battle_ts").game_key.nunique()
print("peak games mapped to #cpr games:", mm.value_counts().sort_index().to_dict())
# looser: hash+score only, with cpr event_time date
c["edate"] = "2026-" + c.event_time.str.slice(0, 5).str.replace("-", "-", regex=False)
m2 = p[["battle_ts", "player_hash", "masterScore", "date"]].drop_duplicates().merge(
    c[["player_hash", "master_score", "edate", "game_key"]],
    left_on=["player_hash", "masterScore", "date"],
    right_on=["player_hash", "master_score", "edate"], how="inner")
print("(hash,score,date) join rows:", len(m2), "unique peak games:", m2.battle_ts.nunique(),
      "unique cpr games:", m2.game_key.nunique())
mm2 = m2.groupby("battle_ts").game_key.nunique()
print("peak games mapped to #cpr games:", mm2.value_counts().sort_index().to_dict())
