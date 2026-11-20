"""Final refits: best on validation, best `fields` (no history) reference, best old_recent-protocol variant that is cheap."""
import json
import sys

import r3_catboost as R

reports = [json.loads(q.read_text()) for q in R.RES.glob("select_*.json")]
ap = lambda r: r["val_late"]["ap"]
picks = {"best_on_validation": max(reports, key=ap),
         "best_fields_reference": max((r for r in reports if r["variant"] == "fields"), key=ap),
         "fields_old_recent": next(r for r in reports if r["variant"] == "fields" and r["train_on"] == "old_recent")}
s = R.splits(R.table())
for tag in sys.argv[1:]:
    c = picks[tag]
    print("FINAL for", tag, c["variant"], c["train_on"], c["params"]["depth"], c["best_iteration"], ap(c), flush=True)
    if not (R.RES / f"final_{tag}.json").exists():
        R.final(s, c, tag)
