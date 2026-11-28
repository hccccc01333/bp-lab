import os
import sys,torch
sys.path.insert(0,"scripts")
import evaluate_selector_v27 as v27
class A:pass
from pathlib import Path
for k,v in dict(meta=Path("runs/agent_kpl_v12_patch/hero_meta.npz"),patch_descriptors=Path("runs/agent_kpl_v12_patch/patch_descriptors.npz"),ranked_meta=Path("data/processed/camp_ranked_meta.npz"),raw_games=Path(os.environ.get("KPL_SOURCE_ROOT", "external_source")) / "data/processed/prematch_games_raw.jsonl",train_start="2026-10-01",train_end="2026-11-01",val_start="2026-10-01",val_end="2026-11-01",test_start="2026-10-01",test_end="2026-11-01",label_smooth=0.0).items():setattr(A,k,v)
a=A();data,table=v27.load_splits(a);d=data["test"]
o=(torch.stack(d["outcome"]).numpy() if isinstance(d["outcome"],list) else d["outcome"].numpy());s=(torch.stack(d["sides"]).numpy() if isinstance(d["sides"],list) else d["sides"].numpy())
print("outcome type",type(d["outcome"]),"shape",o.shape)
print("outcome==sides fraction",float((o==s).mean()))
print("outcome unique",sorted(set(o.tolist())),"sides unique",sorted(set(s.tolist())))
import pandas as pd
g=pd.read_parquet("data/processed/games.parquet");g=g[(g.date>="2026-10-01")&(g.date<"2026-11-01")]
print("games cols",[c for c in g.columns if "series" in c or "game" in c or "match" in c])
print("deck series_ids",d["series_ids"][:5],"game_nos",list(d["game_nos"][:5]))
