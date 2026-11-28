"""Streamlit dashboard + risk scorer for the readmission project.

Run:  streamlit run app/streamlit_app.py
Needs: python src/train_model.py has been run once (creates models/ + reports/).

Historical, analytical use only - NOT a clinical decision tool.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import scoring  # noqa: E402

st.set_page_config(page_title="Hospital Readmission Analytics", layout="wide")

ADMISSION_TYPES = {1: "Emergency", 2: "Urgent", 3: "Elective"}
# Dashboard filter keeps every admission_type_id so totals match the full dataset.
ADMISSION_FILTER = {**ADMISSION_TYPES, 4: "Other", 7: "Other",
                    5: "Unknown", 6: "Unknown", 8: "Unknown"}
DISCHARGE = {1: "Home", 6: "Home with home health", 3: "Skilled nursing facility",
             2: "Short-term hospital", 22: "Rehab facility", 5: "Other inpatient care",
             4: "Intermediate care facility", 7: "Left against medical advice"}
ADMISSION_SOURCES = {7: "Emergency room", 1: "Physician referral", 4: "Transfer from hospital",
                     6: "Transfer from other facility", 2: "Clinic referral"}
CHAPTERS = ["Circulatory", "Respiratory", "Digestive", "Diabetes", "Injury",
            "Genitourinary", "Musculoskeletal", "Neoplasms", "Other"]
AGES = ["[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
        "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)"]


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "diabetes_clean.csv",
                       keep_default_na=False, na_values=[])


@st.cache_resource
def load_model():
    return scoring.load_bundle()


def rate_table(df: pd.DataFrame, col: str, order=None) -> pd.DataFrame:
    t = df.groupby(col)["readmitted_30_days"].agg(["mean", "size"])
    t["readmit_rate_pct"] = (t["mean"] * 100).round(2)
    t = t.rename(columns={"size": "encounters"})[["readmit_rate_pct", "encounters"]]
    return t.reindex(order).dropna() if order else t.sort_values("readmit_rate_pct", ascending=False)


st.title("Hospital readmission analytics")
st.caption("UCI Diabetes 130-US Hospitals (1999-2008). Historical encounters only - "
           "not a clinical decision-making system and not medical advice.")

tab_dash, tab_score, tab_model = st.tabs(["Cohort dashboard", "Risk scorer", "Model report"])

# ------------------------------------------------------------------ dashboard
with tab_dash:
    df = load_data()
    c1, c2 = st.columns(2)
    ages = c1.multiselect("Age bands", AGES, default=AGES)
    labels = ["Emergency", "Urgent", "Elective", "Other", "Unknown"]
    admission = c2.multiselect("Admission type", labels, default=labels)
    adm_ids = [k for k, v in ADMISSION_FILTER.items() if v in admission]
    view = df[df["age"].isin(ages) & df["admission_type_id"].isin(adm_ids)]

    if view.empty:
        st.warning("No encounters match the filters.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Encounters", f"{len(view):,}")
        k2.metric("Unique patients", f"{view['patient_nbr'].nunique():,}")
        k3.metric("30-day readmission rate", f"{view['readmitted_30_days'].mean() * 100:.2f}%")
        k4.metric("Avg stay (days)", f"{view['time_in_hospital'].mean():.1f}")

        left, right = st.columns(2)
        left.subheader("Readmission rate by age band (%)")
        left.bar_chart(rate_table(view, "age", AGES)["readmit_rate_pct"])
        right.subheader("By prior-year inpatient stays (%)")
        right.bar_chart(rate_table(view, "prior_inpatient_visit_band", ["0", "1", "2+"])["readmit_rate_pct"])

        left2, right2 = st.columns(2)
        left2.subheader("By primary diagnosis group (%)")
        left2.bar_chart(rate_table(view, "diag_1_group")["readmit_rate_pct"])
        right2.subheader("High-utilization flag (3+ prior-year visits)")
        right2.dataframe(rate_table(view, "high_utilization_flag"))
        st.caption("Check the encounter counts: small cohorts give noisy rates.")

# ---------------------------------------------------------------------- scorer
with tab_score:
    st.subheader("Relative-risk scorer")
    try:
        bundle = load_model()
    except FileNotFoundError:
        st.error("Model file not found. Run `python src/train_model.py` first.")
        st.stop()

    a, b, c = st.columns(3)
    age = a.selectbox("Age band", AGES, index=7)
    gender = a.selectbox("Gender", ["Female", "Male"])
    race = a.selectbox("Race", ["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "Missing"])
    adm_type = b.selectbox("Admission type", list(ADMISSION_TYPES), format_func=ADMISSION_TYPES.get)
    adm_src = b.selectbox("Admission source", list(ADMISSION_SOURCES), format_func=ADMISSION_SOURCES.get)
    discharge = b.selectbox("Discharge to", list(DISCHARGE), format_func=DISCHARGE.get)
    stay = c.slider("Days in hospital", 1, 14, 4)
    n_diag = c.slider("Number of diagnoses", 1, 16, 7)
    n_med = c.slider("Number of medications", 1, 80, 15)

    d, e, f = st.columns(3)
    n_inp = d.number_input("Inpatient visits, prior year", 0, 20, 0)
    n_emer = e.number_input("Emergency visits, prior year", 0, 20, 0)
    n_out = f.number_input("Outpatient visits, prior year", 0, 40, 0)
    labs = d.slider("Lab procedures", 1, 130, 43)
    procs = e.slider("Procedures", 0, 6, 1)
    dx1 = f.selectbox("Primary diagnosis group", CHAPTERS)
    insulin = d.selectbox("Insulin", ["No", "Steady", "Up", "Down"])
    a1c = e.selectbox("A1C result", ["None", "Norm", ">7", ">8"])
    changed = f.selectbox("Medication change", ["No", "Ch"])

    if st.button("Estimate risk"):
        res = scoring.predict_risk({
            "age": age, "gender": gender, "race": race,
            "admission_type_id": adm_type, "admission_source_id": adm_src,
            "discharge_disposition_id": discharge, "time_in_hospital": stay,
            "num_lab_procedures": labs, "num_procedures": procs, "num_medications": n_med,
            "number_outpatient": n_out, "number_emergency": n_emer, "number_inpatient": n_inp,
            "number_diagnoses": n_diag, "diag_1_group": dx1,
            "diag_2_group": "Other", "diag_3_group": "Other",
            "insulin": insulin, "A1Cresult": a1c, "change": changed,
        }, bundle)
        base = float(load_data()["readmitted_30_days"].mean())
        m1, m2 = st.columns(2)
        m1.metric("Estimated 30-day return probability", f"{res['probability'] * 100:.1f}%",
                  delta=f"{(res['probability'] - base) * 100:+.1f} pts vs dataset average")
        m2.metric("Triage flag", "Review first" if res["flagged"] else "Not flagged")
        st.caption(f"Flag threshold: {res['threshold'] * 100:.1f}% (chosen on out-of-fold "
                   "training predictions to maximise F1). Expect many false alarms - "
                   "precision is about 20%.")
        st.info("Analytical triage signal only. Not for clinical decisions.")

# ----------------------------------------------------------------- model report
with tab_model:
    rep = ROOT / "reports"
    if not (rep / "model_comparison.csv").exists():
        st.info("Run `python src/train_model.py` to generate the report.")
    else:
        st.subheader("Held-out test set (patients never seen in training)")
        st.dataframe(pd.read_csv(rep / "model_comparison.csv"))
        st.subheader("Grouped 5-fold cross-validation (training patients)")
        st.dataframe(pd.read_csv(rep / "cv_scores.csv"))
        st.subheader("Performance by subgroup")
        st.dataframe(pd.read_csv(rep / "fairness.csv"))
        i1, i2 = st.columns(2)
        i1.image(str(ROOT / "images" / "roc_curves.png"))
        i2.image(str(ROOT / "images" / "calibration.png"))
        st.image(str(ROOT / "images" / "feature_importance.png"))
