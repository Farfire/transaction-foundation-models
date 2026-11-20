"""Short protocol trial: replay the 16-payment pilot (XGBoost and CatBoost) from saved arrays."""
from time import perf_counter

import numpy as np
from catboost import CatBoostClassifier

from r3_common import SEQ, digest, evaluate, pca64, pilot, save
from tabformer import RAW_PARAMS, SEED, SPLITS, train_xgb

t = perf_counter()
ids, y, fields = pilot()
ref = np.load(SEQ / "pred_both_plus_fields.npz")
assert np.array_equal(ref["test_id"], ids[2]) and np.array_equal(ref["test_y"], y[2])
emb = {g: pca64([np.load(SEQ / f"{s}_{g}.npy", mmap_mode="r") for s in SPLITS]) for g in ("user", "merchant")}
x = [np.column_stack((f, u, m)) for f, u, m in zip(fields, emb["user"], emb["merchant"])]
xgb = train_xgb(x, y, RAW_PARAMS)
sx = xgb.predict_proba(x[2])[:, 1]
cat = CatBoostClassifier(depth=5, learning_rate=.05, iterations=100, eval_metric="PRAUC", random_seed=SEED,
                         od_type="Iter", od_wait=25, use_best_model=True, verbose=False, thread_count=8,
                         allow_writing_files=False)
cat.fit(x[0], y[0], eval_set=(x[1], y[1]))
sc = cat.predict_proba(x[2])[:, 1]
report = {"cohorts": {s: {"rows": len(a), "frauds": int(a.sum()), "id_sha": digest(i)} for s, a, i in zip(SPLITS, y, ids)},
          "xgb_both_plus_fields": evaluate(y[2], sx), "xgb_reference_ap": float(evaluate(y[2], ref["test_score"])["ap"]),
          "max_abs_diff_vs_saved_scores": float(np.abs(sx - ref["test_score"]).max()),
          "catboost_pilot": evaluate(y[2], sc), "catboost_trees": int(cat.get_best_iteration()) + 1,
          "seed": SEED, "runtime_s": round(perf_counter() - t, 1)}
save("trial_pilot_replay", report)
print(report)
