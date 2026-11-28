"""Load data/raw with the app's own loader and write the engineered panel, the rankings and every edition table as
JSON, so the result in the browser runtime (browser_demo/verify.html) can be compared with the desktop one.

    python browser_demo/verify_data.py <project root> <out.json>
"""
import json, os, sys, warnings
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); os.chdir(root)
warnings.simplefilter("ignore")
import pandas as pd
from src.data_loader import load_bundle
from src.feature_engineering import engineer_panel
b = load_bundle()
frame = engineer_panel(b.panel)
def dump(df):
    return {c: [None if pd.isna(v) else (v if isinstance(v, (int, float, str, bool)) else str(v)) for v in df[c].tolist()] for c in df.columns}
res = {"rankings": dump(b.rankings), "rankings_shape": list(b.rankings.shape), "rankings_source": str(b.rankings_source),
       "editions_dump": {str(k): dump(v) for k, v in b.editions.items()},
       "pandas": pd.__version__, "shape": list(frame.shape), "panel_source": str(b.panel_source),
       "cols": {c: [None if pd.isna(v) else (v if isinstance(v, (int, float, str, bool)) else str(v)) for v in frame[c].tolist()] for c in frame.columns},
       "editions": {k: list(v.shape) for k, v in (getattr(b, "editions", {}) or {}).items()} if isinstance(getattr(b, "editions", None), dict) else str(type(getattr(b, "editions", None)))}
json.dump(res, open(out, "w"), default=str)
print(res["shape"], res["panel_source"])
