"""Score one hospital encounter with the saved readmission model.

Used by the Streamlit app (app/streamlit_app.py) and by tests/test_scoring.py.
Not a clinical tool: it ranks historical-style encounters by relative risk.
"""

from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "readmission_model.joblib"

MEDICATION_COLUMNS = ["metformin", "repaglinide", "nateglinide", "glimepiride",
                      "glipizide", "glyburide", "pioglitazone", "rosiglitazone",
                      "insulin", "glyburide-metformin"]

# Same bands as src/feature_engineering.py (checked against it in tests).
def diagnosis_count_band(n: int) -> str:
    return "Low (1-3)" if n <= 3 else "Medium (4-6)" if n <= 6 else "High (7+)"


def medication_count_band(n: int) -> str:
    return "Low (1-10)" if n <= 10 else "Medium (11-20)" if n <= 20 else "High (21+)"


def prior_inpatient_band(n: int) -> str:
    return "0" if n <= 0 else "1" if n == 1 else "2+"


def length_of_stay_band(days: int) -> str:
    return "Short (1-2)" if days <= 2 else "Medium (3-4)" if days <= 4 else "Long (5+)"


def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


def build_features(inputs: dict, bundle: dict) -> pd.DataFrame:
    """Turn a dict of user-level inputs into the exact column set the model expects.

    Required keys: age, gender, race, admission_type_id, discharge_disposition_id,
    admission_source_id, time_in_hospital, num_lab_procedures, num_procedures,
    num_medications, number_outpatient, number_emergency, number_inpatient,
    number_diagnoses, diag_1_group, diag_2_group, diag_3_group.
    Optional: max_glu_serum, A1Cresult, change, diabetesMed and the medication
    columns (default: "None" / "No").
    """
    row = dict(inputs)
    for c in ("max_glu_serum", "A1Cresult"):
        row.setdefault(c, "None")
    row.setdefault("change", "No")
    row.setdefault("diabetesMed", "Yes")
    for m in MEDICATION_COLUMNS:
        row.setdefault(m, "No")

    for c in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
        row[c] = str(row[c])

    row["diagnosis_count_band"] = diagnosis_count_band(int(row["number_diagnoses"]))
    row["medication_count_band"] = medication_count_band(int(row["num_medications"]))
    row["prior_inpatient_visit_band"] = prior_inpatient_band(int(row["number_inpatient"]))
    row["length_of_stay_band"] = length_of_stay_band(int(row["time_in_hospital"]))
    total_prior = (int(row["number_outpatient"]) + int(row["number_emergency"])
                   + int(row["number_inpatient"]))
    row["high_utilization_flag"] = int(total_prior >= 3)

    missing = [c for c in bundle["feature_columns"] if c not in row]
    if missing:
        raise KeyError(f"missing model inputs: {missing}")
    return pd.DataFrame([{c: row[c] for c in bundle["feature_columns"]}])


def predict_risk(inputs: dict, bundle: dict) -> dict:
    X = build_features(inputs, bundle)
    raw = float(bundle["pipeline"].predict_proba(X)[:, 1][0])
    prob = float(bundle["calibrator"].predict([raw])[0])
    return {
        "probability": prob,
        "flagged": prob >= bundle["threshold"],
        "threshold": bundle["threshold"],
        "excluded": int(inputs["discharge_disposition_id"]) in bundle["excluded_discharge_ids"],
    }
