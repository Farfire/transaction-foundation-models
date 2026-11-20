"""Label-shuffle control and feature-group ablations on the trial config (audit only, validation rows)."""
import json
import sys

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

import r3_catboost as R

s = R.splits(R.table())
early, late = s["val_early"], s["val_late"]
cols = R.columns(s["test"], "fields_allhist")
mode = sys.argv[1]
if mode == "shuffle":
    rng = np.random.default_rng(42)
    early = early.with_columns(pl.Series("fraud", rng.permutation(early["fraud"].to_numpy())))
else:
    cols = [c for c in cols if not any(c.startswith(p) or c == p for p in sys.argv[2].split(","))]
m = R.model({"depth": 6, "learning_rate": .1}, 100)
m.fit(R.pool(early, cols), eval_set=R.pool(late, cols), early_stopping_rounds=300, use_best_model=True)
sc = m.predict_proba(R.pool(late, cols))[:, 1]
ap = average_precision_score(late["fraud"].to_numpy(), sc)
imp = dict(sorted(zip(cols, m.get_feature_importance().round(1).tolist()), key=lambda kv: -kv[1])[:8])
r = {"mode": mode, "dropped": sys.argv[2] if len(sys.argv) > 2 else None, "ap": ap, "best_it": int(m.get_best_iteration()), "imp": imp}
print("RESULT", r)
json.dump(r, open(R.RES / f"audit_{mode}_{(sys.argv[2] if len(sys.argv) > 2 else '').replace(',', '+')}.json", "w"), default=float)
