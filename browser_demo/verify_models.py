"""Predict with every committed model on every country-year of the engineered panel (2,199 rows).

Run it with the pinned desktop libraries (it builds the panel with the app's own loader and writes verify_frame.csv
next to the output), then inside the browser runtime with that CSV placed in the project root (browser_demo/verify.html),
and compare. The largest |difference| per model goes into browser_demo/verified_models.json; build.py ships only
models whose predictions match.

    python browser_demo/verify_models.py <project root> <out.json>
"""
import json, os, sys, warnings
root, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, root); os.chdir(root)
import numpy as np, pandas as pd, joblib, sklearn
warnings.simplefilter("ignore")
frame_csv = os.path.join(os.path.dirname(os.path.abspath(out)), "verify_frame.csv")
if os.path.exists("verify_frame.csv"):
    frame = pd.read_csv("verify_frame.csv")
else:
    from src.data_loader import load_bundle
    from src.feature_engineering import engineer_panel
    frame = engineer_panel(load_bundle().panel)
    frame.to_csv(frame_csv, index=False)
reg = json.load(open("models/registry.json"))
res = {"sklearn": sklearn.__version__, "n": len(frame), "pred": {}}
for name, meta in sorted(reg.items()):
    feats = meta.get("features")
    path = f"models/{name}.joblib"
    if not os.path.exists(path):
        continue
    try:
        pipe = joblib.load(path)
        X = frame[feats]
        res["pred"][name] = [float(v) for v in pipe.predict(X)]
    except Exception as e:
        res["pred"][name] = f"ERROR {type(e).__name__}: {e}"[:300]
json.dump(res, open(out, "w"))
print("models", len(res["pred"]), "rows", len(frame))
