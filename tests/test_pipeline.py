"""Sanity tests for the data + model pipeline.

Run:  python tests/test_pipeline.py      (or: pytest tests/)
Needs data/processed/diabetes_clean.csv and, for the last test, models/ from train_model.py
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import feature_engineering as fe  # noqa: E402
import scoring  # noqa: E402
import train_model as tm  # noqa: E402

CSV = ROOT / "data" / "processed" / "diabetes_clean.csv"


def _df():
    return pd.read_csv(CSV, keep_default_na=False, na_values=[])


def test_test_not_done_label_survives():
    """'None' (test not done) must not turn into blanks / NULLs."""
    df = _df()
    for col in ("A1Cresult", "max_glu_serum"):
        assert (df[col] == "").sum() == 0, f"{col} has blank cells"
        assert (df[col] == "None").sum() > 0


def test_no_patient_in_both_train_and_test():
    X, y, groups, info = tm.load_data()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=tm.SEED).split(X, y, groups))
    assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[te]))


def test_death_hospice_rows_excluded():
    X, y, groups, info = tm.load_data()
    assert not X["discharge_disposition_id"].astype(int).isin(tm.DEATH_HOSPICE_IDS).any()
    assert info["rows_excluded_death_hospice"] > 0


def test_target_not_in_features():
    X, y, groups, info = tm.load_data()
    for banned in (tm.TARGET, tm.GROUP_COL, "diag_1", "diag_2", "diag_3"):
        assert banned not in X.columns


def test_icd9_chapters():
    f = fe.icd9_chapter
    assert f("250.83") == "Diabetes"
    assert f("428") == "Circulatory" and f("785") == "Circulatory"
    assert f("486") == "Respiratory" and f("786") == "Respiratory"
    assert f("575") == "Digestive"
    assert f("V57") == "Other" and f("E888") == "Other"
    assert f("Missing") == "Missing"


def test_scoring_bands_match_feature_engineering():
    df = _df().sample(500, random_state=1)
    for _, r in df.iterrows():
        assert scoring.diagnosis_count_band(r.number_diagnoses) == r.diagnosis_count_band
        assert scoring.medication_count_band(r.num_medications) == r.medication_count_band
        assert scoring.prior_inpatient_band(r.number_inpatient) == str(r.prior_inpatient_visit_band)
        assert scoring.length_of_stay_band(r.time_in_hospital) == r.length_of_stay_band
        total = r.number_outpatient + r.number_emergency + r.number_inpatient
        assert int(total >= 3) == r.high_utilization_flag


def test_predict_risk_end_to_end():
    bundle = scoring.load_bundle()
    low = scoring.predict_risk({
        "age": "[40-50)", "gender": "Female", "race": "Caucasian",
        "admission_type_id": 3, "admission_source_id": 1, "discharge_disposition_id": 1,
        "time_in_hospital": 2, "num_lab_procedures": 30, "num_procedures": 0,
        "num_medications": 8, "number_outpatient": 0, "number_emergency": 0,
        "number_inpatient": 0, "number_diagnoses": 4, "diag_1_group": "Diabetes",
        "diag_2_group": "Other", "diag_3_group": "Other"}, bundle)
    high = scoring.predict_risk({
        "age": "[70-80)", "gender": "Male", "race": "Caucasian",
        "admission_type_id": 1, "admission_source_id": 7, "discharge_disposition_id": 3,
        "time_in_hospital": 9, "num_lab_procedures": 60, "num_procedures": 2,
        "num_medications": 25, "number_outpatient": 2, "number_emergency": 2,
        "number_inpatient": 3, "number_diagnoses": 9, "diag_1_group": "Circulatory",
        "diag_2_group": "Circulatory", "diag_3_group": "Diabetes"}, bundle)
    assert 0 <= low["probability"] <= 1 and 0 <= high["probability"] <= 1
    assert high["probability"] > low["probability"]


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                failed += 1
                print("FAIL", name, "->", repr(e))
    sys.exit(1 if failed else 0)
