"""Train and evaluate the 30-day readmission models (leak-free version).

What this script does differently from a plain "train_test_split" notebook:

  1. PATIENT-LEVEL SPLIT. The data has 101,766 encounters but only ~71.5k
     patients. A random row split would put the same patient in train and test.
     Here the split, the hyper-parameter search and the cross-validation are all
     grouped by `patient_nbr`, so no patient is ever on both sides.
  2. Preprocessing lives INSIDE a sklearn Pipeline, so encoders/scalers are fit
     on training folds only.
  3. Patients who died or went to hospice (discharge ids 11, 13, 14, 19, 20, 21)
     are excluded from modelling - they cannot be readmitted, which would
     otherwise make the target look easier than it is.
  4. Threshold and probability calibration are learned from out-of-fold
     predictions on the TRAINING patients only; the test set is touched once.
  5. Reports: CV mean +/- std, patient-level bootstrap CIs on the test set,
     calibration (Brier), permutation importance, and a fairness table.

Outputs
  models/readmission_model.joblib   pipeline + calibrator + threshold
  reports/metrics.json              all numbers quoted in the README
  reports/model_comparison.csv      test-set comparison table
  reports/cv_scores.csv             grouped 5-fold CV scores
  reports/fairness.csv              recall / AUC by race, gender, age band
  reports/permutation_importance.csv
  images/confusion_matrices.png, roc_curves.png, pr_curves.png,
  images/calibration.png, images/feature_importance.png

Run:  python src/train_model.py                 (HistGradientBoosting, default)
      python src/train_model.py --model xgboost (needs `pip install xgboost`)
      python src/train_model.py --fast          (tiny grid, for a quick smoke test)
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             brier_score_loss, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "diabetes_clean.csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
IMAGE_DIR = PROJECT_ROOT / "images"

SEED = 42
TARGET = "readmitted_30_days"
GROUP_COL = "patient_nbr"
# Expired / hospice discharges: these encounters cannot be followed by a readmission.
DEATH_HOSPICE_IDS = [11, 13, 14, 19, 20, 21]
# Integer codes that are really categories (not quantities) -> one-hot, not scaled.
ID_COLUMNS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
# Dropped from X: identifiers, the target, raw 700+ level ICD codes (we use the
# 9-level chapter groups instead) and age_group (duplicate of `age`).
DROP_COLUMNS = [GROUP_COL, TARGET, "diag_1", "diag_2", "diag_3", "age_group"]


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data():
    df = pd.read_csv(DATA_PATH, keep_default_na=False, na_values=[])
    n_before = len(df)
    df = df[~df["discharge_disposition_id"].isin(DEATH_HOSPICE_IDS)].reset_index(drop=True)
    info = {
        "rows_total": int(n_before),
        "rows_excluded_death_hospice": int(n_before - len(df)),
        "rows_modelled": int(len(df)),
        "patients_modelled": int(df[GROUP_COL].nunique()),
        "positive_rate_modelled": float(df[TARGET].mean()),
    }
    y = df[TARGET].astype(int)
    groups = df[GROUP_COL]
    X = df.drop(columns=DROP_COLUMNS).copy()
    for c in ID_COLUMNS:
        X[c] = X[c].astype(str)
    return X, y, groups, info


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num = [c for c in X.columns if c not in cat]
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=20, sparse_output=False), cat),
        ("num", StandardScaler(), num),
    ])


# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
def make_lr(C=1.0):
    return LogisticRegression(C=C, max_iter=2000, class_weight="balanced")


def make_gb(kind: str, scale_pos_weight: float, **params):
    if kind == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as e:  # pragma: no cover
            raise SystemExit("xgboost not installed: pip install xgboost "
                             "(or run without --model xgboost)") from e
        defaults = dict(n_estimators=200, max_depth=4, learning_rate=0.1,
                        subsample=0.8, colsample_bytree=0.8,
                        scale_pos_weight=scale_pos_weight, random_state=SEED,
                        n_jobs=-1, eval_metric="logloss")
        defaults.update(params)
        return XGBClassifier(**defaults)
    defaults = dict(max_iter=200, learning_rate=0.1, max_leaf_nodes=15,
                    min_samples_leaf=50, l2_regularization=1.0,
                    class_weight="balanced", random_state=SEED)
    defaults.update(params)
    return HistGradientBoostingClassifier(**defaults)


def gb_grid(kind: str, fast: bool):
    if kind == "xgboost":
        g = {"clf__max_depth": [3, 5], "clf__n_estimators": [150, 300],
             "clf__learning_rate": [0.05, 0.1]}
        return {"clf__max_depth": [3], "clf__n_estimators": [100]} if fast else g
    g = {"clf__max_leaf_nodes": [8, 15, 31], "clf__learning_rate": [0.05, 0.1],
         "clf__max_iter": [150, 300]}
    return {"clf__max_leaf_nodes": [15], "clf__max_iter": [100]} if fast else g


# --------------------------------------------------------------------------- #
# Metrics helpers
# --------------------------------------------------------------------------- #
def score_row(name, y_true, prob, pred):
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "pr_auc": average_precision_score(y_true, prob),
    }


def best_f1_threshold(y_true, prob):
    prec, rec, thr = precision_recall_curve(y_true, prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def oof_predict(pipe_factory, X, y, groups, n_splits=5):
    """Grouped out-of-fold probabilities + per-fold ROC-AUC / PR-AUC."""
    oof = np.zeros(len(y))
    aucs, praucs = [], []
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        m = pipe_factory()
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof[va] = p
        aucs.append(roc_auc_score(y.iloc[va], p))
        praucs.append(average_precision_score(y.iloc[va], p))
    return oof, np.array(aucs), np.array(praucs)


def patient_bootstrap_ci(y, prob, groups, n_boot=200, seed=SEED):
    """95% CI for ROC-AUC / PR-AUC, resampling PATIENTS (not rows)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    prob = np.asarray(prob)
    idx_by_group = pd.Series(np.arange(len(y))).groupby(np.asarray(groups)).apply(np.array)
    keys = idx_by_group.index.to_numpy()
    aucs, praucs = [], []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate(idx_by_group.iloc[pick].to_numpy())
        if y[idx].min() == y[idx].max():
            continue
        aucs.append(roc_auc_score(y[idx], prob[idx]))
        praucs.append(average_precision_score(y[idx], prob[idx]))
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    return {"roc_auc_ci95": ci(aucs), "pr_auc_ci95": ci(praucs), "n_boot": len(aucs)}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_all(y_te, probs, preds, calib, importance_df, gb_label):
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    # confusion matrices
    names = list(preds)
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.8))
    for ax, n in zip(np.atleast_1d(axes), names):
        cm = confusion_matrix(y_te, preds[n])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["No", "Yes"])
        ax.set_yticks([0, 1], ["No", "Yes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(n, fontsize=9)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "confusion_matrices.png", dpi=120)
    plt.close(fig)

    # ROC + PR
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for n, p in probs.items():
        fpr, tpr, _ = roc_curve(y_te, p)
        ax.plot(fpr, tpr, label=f"{n} (AUC {roc_auc_score(y_te, p):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - patient-held-out test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "roc_curves.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    for n, p in probs.items():
        pr, rc, _ = precision_recall_curve(y_te, p)
        ax.plot(rc, pr, label=f"{n} (AP {average_precision_score(y_te, p):.3f})")
    ax.axhline(float(np.mean(y_te)), color="k", ls="--", lw=0.8, label="no-skill")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall - patient-held-out test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "pr_curves.png", dpi=120)
    plt.close(fig)

    # calibration
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for lab, p in calib.items():
        frac, mean_pred = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", label=lab)
    ax.plot([0, 0.4], [0, 0.4], "k--", lw=0.8, label="perfect")
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed readmission rate")
    ax.set_title("Calibration (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "calibration.png", dpi=120)
    plt.close(fig)

    # permutation importance
    top = importance_df.head(15).sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"],
            color="#2980b9")
    ax.set_title(f"Top 15 features - permutation importance ({gb_label})")
    ax.set_xlabel("Drop in test ROC-AUC when the feature is shuffled")
    fig.tight_layout()
    fig.savefig(IMAGE_DIR / "feature_importance.png", dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["hgb", "xgboost"], default="hgb")
    ap.add_argument("--fast", action="store_true", help="tiny grid, quick smoke test")
    args = ap.parse_args()
    kind = args.model
    gb_label = "XGBoost" if kind == "xgboost" else "HistGradientBoosting"
    t0 = time.time()

    X, y, groups, info = load_data()
    print(f"Modelling {info['rows_modelled']:,} encounters / "
          f"{info['patients_modelled']:,} patients "
          f"({info['rows_excluded_death_hospice']:,} death/hospice rows excluded); "
          f"positive rate {info['positive_rate_modelled']:.4f}")

    # ---- 1. patient-level train/test split --------------------------------
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y.iloc[tr_idx].reset_index(drop=True), y.iloc[te_idx].reset_index(drop=True)
    g_tr, g_te = groups.iloc[tr_idx].reset_index(drop=True), groups.iloc[te_idx].reset_index(drop=True)
    overlap = set(g_tr) & set(g_te)
    assert not overlap, "patient leakage: same patient in train and test"
    info.update({"train_rows": int(len(X_tr)), "test_rows": int(len(X_te)),
                 "train_patients": int(g_tr.nunique()), "test_patients": int(g_te.nunique()),
                 "patient_overlap_train_test": 0})
    print(f"Train {len(X_tr):,} rows / {g_tr.nunique():,} patients | "
          f"Test {len(X_te):,} rows / {g_te.nunique():,} patients | overlap 0")

    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    pre = make_preprocessor(X_tr)

    def pipe(clf):
        return Pipeline([("pre", make_preprocessor(X_tr)), ("clf", clf)])

    # ---- 2. models + grouped hyper-parameter search -----------------------
    inner_cv = GroupKFold(n_splits=3)

    lr_base = pipe(make_lr()).fit(X_tr, y_tr)
    gb_base = pipe(make_gb(kind, spw)).fit(X_tr, y_tr)

    print("Tuning logistic regression (grouped CV)...")
    gs_lr = GridSearchCV(pipe(make_lr()), {"clf__C": [0.01, 0.1, 1.0]},
                         cv=inner_cv, scoring="roc_auc", n_jobs=1)
    gs_lr.fit(X_tr, y_tr, groups=g_tr)
    lr_tuned = gs_lr.best_estimator_

    print(f"Tuning {gb_label} (grouped CV)...")
    gs_gb = GridSearchCV(pipe(make_gb(kind, spw)), gb_grid(kind, args.fast),
                         cv=inner_cv, scoring="roc_auc", n_jobs=1)
    gs_gb.fit(X_tr, y_tr, groups=g_tr)
    gb_tuned = gs_gb.best_estimator_
    best_params = {k.replace("clf__", ""): (v.item() if hasattr(v, "item") else v)
                   for k, v in gs_gb.best_params_.items()}
    print("Best params:", best_params, "| inner CV AUC %.4f" % gs_gb.best_score_)

    # ---- 3. grouped 5-fold CV on training patients (OOF) ------------------
    print("Grouped 5-fold CV (out-of-fold predictions)...")
    lr_params = {"C": gs_lr.best_params_["clf__C"]}
    oof_lr, lr_aucs, lr_praucs = oof_predict(lambda: pipe(make_lr(**lr_params)), X_tr, y_tr, g_tr)
    oof_gb, gb_aucs, gb_praucs = oof_predict(
        lambda: pipe(make_gb(kind, spw, **best_params)), X_tr, y_tr, g_tr)
    cv_df = pd.DataFrame({
        "model": ["Logistic Regression (tuned)", f"{gb_label} (tuned)"],
        "cv_roc_auc_mean": [lr_aucs.mean(), gb_aucs.mean()],
        "cv_roc_auc_std": [lr_aucs.std(), gb_aucs.std()],
        "cv_pr_auc_mean": [lr_praucs.mean(), gb_praucs.mean()],
        "cv_pr_auc_std": [lr_praucs.std(), gb_praucs.std()],
    })

    # ---- 4. calibration + threshold from OOF (train patients only) --------
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof_gb, y_tr)
    oof_cal = iso.predict(oof_gb)
    threshold, oof_f1 = best_f1_threshold(y_tr, oof_cal)
    print(f"OOF-chosen threshold on calibrated probability: {threshold:.3f} (OOF F1 {oof_f1:.3f})")

    # ---- 5. single, final evaluation on held-out patients -----------------
    p_lr_base = lr_base.predict_proba(X_te)[:, 1]
    p_lr = lr_tuned.predict_proba(X_te)[:, 1]
    p_gb_base = gb_base.predict_proba(X_te)[:, 1]
    p_gb = gb_tuned.predict_proba(X_te)[:, 1]
    p_gb_cal = iso.predict(p_gb)

    rule_score = X_te["number_inpatient"].to_numpy().astype(float)
    rule_pred = (rule_score >= 2).astype(int)

    rows = [
        score_row("Rule: 2+ prior inpatient stays", y_te, rule_score, rule_pred),
        score_row("Logistic Regression (baseline)", y_te, p_lr_base, (p_lr_base >= 0.5).astype(int)),
        score_row("Logistic Regression (tuned)", y_te, p_lr, (p_lr >= 0.5).astype(int)),
        score_row(f"{gb_label} (baseline)", y_te, p_gb_base, (p_gb_base >= 0.5).astype(int)),
        score_row(f"{gb_label} (tuned, thr 0.5)", y_te, p_gb, (p_gb >= 0.5).astype(int)),
        score_row(f"{gb_label} (tuned, calibrated, thr {threshold:.2f})", y_te, p_gb_cal,
                  (p_gb_cal >= threshold).astype(int)),
    ]
    comp = pd.DataFrame(rows)
    final_name = rows[-1]["model"]
    prevalence = float(y_te.mean())

    ci = patient_bootstrap_ci(y_te, p_gb_cal, g_te)
    brier_raw = float(brier_score_loss(y_te, p_gb))
    brier_cal = float(brier_score_loss(y_te, p_gb_cal))
    brier_noskill = float(prevalence * (1 - prevalence))

    # ---- 6. permutation importance (raw feature level) --------------------
    print("Permutation importance on test set...")
    pi = permutation_importance(gb_tuned, X_te, y_te, scoring="roc_auc",
                                n_repeats=3, random_state=SEED, n_jobs=1)
    imp = pd.DataFrame({"feature": X_te.columns, "importance_mean": pi.importances_mean,
                        "importance_std": pi.importances_std}
                       ).sort_values("importance_mean", ascending=False).reset_index(drop=True)

    # ---- 7. fairness: performance by subgroup (final model) ---------------
    pred_final = (p_gb_cal >= threshold).astype(int)
    fair_rows = []
    for col in ["race", "gender", "age"]:
        for val, idx in X_te.groupby(col).groups.items():
            idx = np.asarray(list(idx))
            yy, pp, pr = y_te.iloc[idx], p_gb_cal[idx], pred_final[idx]
            n, pos = len(idx), int(yy.sum())
            ok = n >= 300 and pos >= 30 and yy.nunique() == 2
            fair_rows.append({
                "attribute": col, "group": val, "n": n, "positives": pos,
                "readmit_rate": round(pos / n, 4),
                "flagged_rate": round(float(pr.mean()), 4),
                "recall": round(float(recall_score(yy, pr)), 4) if ok else None,
                "roc_auc": round(float(roc_auc_score(yy, pp)), 4) if ok else None,
                "note": "" if ok else "too few rows/positives for stable metrics",
            })
    fair = pd.DataFrame(fair_rows)

    # ---- 8. save everything -----------------------------------------------
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    cat_levels = {c: sorted(X_tr[c].astype(str).unique().tolist())
                  for c in X_tr.select_dtypes(include=["object", "string"]).columns}
    joblib.dump({
        "pipeline": gb_tuned, "calibrator": iso, "threshold": threshold,
        "feature_columns": X_tr.columns.tolist(), "category_levels": cat_levels,
        "model_name": gb_label, "excluded_discharge_ids": DEATH_HOSPICE_IDS,
        "train_medians": X_tr.select_dtypes(include=[np.number]).median().to_dict(),
    }, MODEL_DIR / "readmission_model.joblib", compress=3)

    comp.round(4).to_csv(REPORT_DIR / "model_comparison.csv", index=False)
    cv_df.round(4).to_csv(REPORT_DIR / "cv_scores.csv", index=False)
    fair.to_csv(REPORT_DIR / "fairness.csv", index=False)
    imp.round(5).to_csv(REPORT_DIR / "permutation_importance.csv", index=False)

    metrics = {
        "data": info,
        "model": gb_label,
        "best_params": best_params,
        "split": "GroupShuffleSplit by patient_nbr (80/20), seed 42",
        "threshold_calibrated_prob": threshold,
        "test_prevalence": prevalence,
        "final_model_row": final_name,
        "test": comp.round(4).to_dict(orient="records"),
        "bootstrap_ci_final_model": ci,
        "cv": cv_df.round(4).to_dict(orient="records"),
        "brier": {"raw_balanced_model": brier_raw, "calibrated": brier_cal,
                  "no_skill": brier_noskill},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    plot_all(
        y_te,
        probs={"Rule (2+ inpatient)": rule_score / max(rule_score.max(), 1),
               "Logistic Regression (tuned)": p_lr,
               f"{gb_label} (tuned)": p_gb},
        preds={"Logistic Regression (tuned)": (p_lr >= 0.5).astype(int),
               f"{gb_label} thr 0.5": (p_gb >= 0.5).astype(int),
               f"{gb_label} calibrated thr {threshold:.2f}": pred_final},
        calib={"before calibration": p_gb, "after isotonic calibration": p_gb_cal},
        importance_df=imp, gb_label=gb_label,
    )

    pd.set_option("display.width", 200)
    print("\nTEST SET (held-out patients)")
    print(comp.round(3).to_string(index=False))
    print("\nGrouped 5-fold CV (train patients)")
    print(cv_df.round(3).to_string(index=False))
    print(f"\nFinal model 95% patient-bootstrap CI: ROC-AUC {ci['roc_auc_ci95']}, "
          f"PR-AUC {ci['pr_auc_ci95']}")
    print(f"Brier: raw {brier_raw:.4f} | calibrated {brier_cal:.4f} | no-skill {brier_noskill:.4f}")
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
