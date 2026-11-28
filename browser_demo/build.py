"""Build the static, in-browser version of World Happiness AI Lab (Streamlit running on Pyodide via stlite).

    python browser_demo/build.py            # writes browser_demo/dist/  (index.html, app.zip, README.md)

The output is a plain static site; it is published as a free *static* Hugging Face Space.

What it contains, and why:
* Only models listed in ``verified_models.json`` with a max prediction difference below ``TOLERANCE``. That file
  records, for every committed model, the largest |difference| between its Life Ladder predictions in the browser
  runtime and with the pinned desktop libraries, over all 2,199 country-years (``verify_models.py``). The XGBoost
  models do not reproduce in the browser's older XGBoost build, so they are left out (their precomputed metrics in
  ``outputs/reports`` are still shown on the comparison pages).
* The datasets in ``data/raw`` (as in this repository); ``verify_data.py`` checked that the browser builds the same
  panel from them.
* ``WHL_BROWSER_DEMO=1`` turns on the browser-demo behaviour: banner, no training page, no live SHAP.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DIST = HERE / "dist"
TOLERANCE = 1e-9

# Pyodide's own builds (scikit-learn 1.8.0, NumPy 2.4, pandas 3.0, statsmodels 0.14.6) plus pure-Python wheels
# from PyPI. xgboost is installed only so model names resolve; no XGBoost model is shipped.
REQUIREMENTS = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "matplotlib", "pyyaml", "joblib", "xlrd",
                "python-calamine", "requests", "xgboost", "plotly==7.1.0", "seaborn==0.13.2", "openpyxl==3.1.5"]
ENV = {"WHL_BROWSER_DEMO": "1"}
SKIP_PREFIXES = ("tests/", "notebooks/", "scripts/", "docs/", ".github/", "browser_demo/")
SKIP_FILES = {".gitignore", "requirements.txt", "requirements-dev.txt", "PROJECT_REPORT.md"}

SPACE_README = """---
title: World Happiness AI Lab
emoji: 🌍
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
license: mit
short_description: World Happiness Report analysis lab running in your browser
---

Browser-only demo of [World Happiness AI Lab](https://github.com/aarushagrawal267-maker/world-happiness-ai-lab):
the Streamlit app runs on Pyodide (WebAssembly) via stlite. Built with `browser_demo/build.py`.
Data: World Happiness Report (cite the report) and the Kaggle *unsdsn/world-happiness* files (CC0).
"""


def main() -> None:
    verified = json.loads((HERE / "verified_models.json").read_text())
    ok = {k: d for k, d in verified["max_abs_diff"].items() if d is not None and d < TOLERANCE}
    tracked = subprocess.run(["git", "-C", str(ROOT), "ls-files"], check=True, capture_output=True, text=True).stdout.split()

    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)
    with zipfile.ZipFile(DIST / "app.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for rel in tracked:
            if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES or rel.endswith(".md"):
                continue
            if rel.startswith("models/") and rel.endswith(".joblib") and Path(rel).stem not in ok:
                continue  # model that did not reproduce in the browser
            if rel == "models/registry.json":
                reg = json.loads((ROOT / rel).read_text())
                zf.writestr(rel, json.dumps({k: v for k, v in reg.items() if k in ok}, indent=2))
                continue
            zf.write(ROOT / rel, rel)
        zf.writestr("models/browser_verified.json", json.dumps({**verified, "max_abs_diff": ok}, indent=2))

    html = (HERE / "index.html").read_text()
    html = html.replace("__REQUIREMENTS__", json.dumps(REQUIREMENTS)).replace("__ENV__", json.dumps(ENV))
    (DIST / "index.html").write_text(html)
    (DIST / "README.md").write_text(SPACE_README)
    print(f"Built {DIST} with {len(ok)} models")
    print(f"Left out: {', '.join(sorted(set(verified['max_abs_diff']) - set(ok))) or 'none'}")


if __name__ == "__main__":
    main()
