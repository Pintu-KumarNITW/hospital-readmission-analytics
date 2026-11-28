"""How much does a random ROW split inflate the score vs a PATIENT split?

Trains the same tuned model twice on the same modelled data (same params):
  A) random 80/20 row split  (patients can appear on both sides)
  B) patient-level 80/20 split (what train_model.py uses)
and compares held-out ROC-AUC / PR-AUC over several seeds.

Run:  python src/leakage_check.py        (writes reports/leakage_check.json)
"""

import json
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline

import train_model as tm

SEEDS = [0, 1, 2, 3, 4]


def main():
    X, y, groups, info = tm.load_data()
    meta = json.loads((tm.REPORT_DIR / "metrics.json").read_text())
    params = meta["best_params"]
    spw = float((y == 0).sum() / (y == 1).sum())
    out = {"random_row_split": [], "patient_split": []}
    for seed in SEEDS:
        for name in ("random_row_split", "patient_split"):
            if name == "random_row_split":
                tr, te = train_test_split(np.arange(len(y)), test_size=0.2,
                                          random_state=seed, stratify=y)
            else:
                tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2,
                                                random_state=seed).split(X, y, groups))
            pipe = Pipeline([("pre", tm.make_preprocessor(X)),
                             ("clf", tm.make_gb("hgb", spw, **params))])
            pipe.fit(X.iloc[tr], y.iloc[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            out[name].append({
                "seed": seed,
                "roc_auc": roc_auc_score(y.iloc[te], p),
                "pr_auc": average_precision_score(y.iloc[te], p),
                "patients_in_both_train_and_test": int(len(set(groups.iloc[tr]) & set(groups.iloc[te]))),
            })
            print(name, seed, round(out[name][-1]["roc_auc"], 4),
                  "shared patients:", out[name][-1]["patients_in_both_train_and_test"])
    summary = {k: {"roc_auc_mean": float(np.mean([r["roc_auc"] for r in v])),
                   "pr_auc_mean": float(np.mean([r["pr_auc"] for r in v])),
                   "shared_patients_mean": float(np.mean([r["patients_in_both_train_and_test"] for r in v]))}
               for k, v in out.items()}
    out["summary"] = summary
    (tm.REPORT_DIR / "leakage_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
