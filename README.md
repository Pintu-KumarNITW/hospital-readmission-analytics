# Hospital Readmission Analytics

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-336791)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-orange)

An end-to-end healthcare analytics project using **101,766 hospital encounters** from the UCI Diabetes 130-US Hospitals dataset (130 US hospitals, 1999–2008). It combines data cleaning, feature engineering, PostgreSQL/SQL analysis, exploratory data analysis, statistical testing, patient-level machine learning, and an interactive Streamlit dashboard.

> **Important:** This is a retrospective educational analytics project. It is not a clinically validated system, does not provide medical advice, and must not be used to make patient-care decisions.

## Dashboard preview

The Streamlit application opens with three tabs: **Cohort dashboard**, **Risk scorer**, and **Model report**. The cohort dashboard includes age/admission filters, encounter-level KPI cards, readmission charts, diagnosis-group analysis, and a high-utilization summary.

![Hospital Readmission Analytics dashboard preview](images/dashboard-preview.svg)

*Illustrative layout preview only. The live dashboard calculates chart values from the processed dataset; the preview image uses placeholder chart values.*

### Risk scorer

Enter encounter details such as age band, admission type/source, discharge destination, length of stay, diagnoses, medications, prior-year visits, lab/procedure counts, insulin and A1C information. Click **Estimate risk** to display the estimated 30-day return probability, its difference from the dataset average, and a triage flag.

![Risk scorer interface preview](images/risk-scorer-preview.svg)

*Illustrative interface preview. The live result is calculated by the saved model after the project data and model bundle have been prepared.*

### Model report

The Model report tab displays held-out test-set model comparisons, grouped five-fold cross-validation scores, subgroup performance/fairness metrics, ROC curves, calibration plots, and feature importance.

![Model report interface preview](images/model-report-preview.svg)

*Illustrative interface preview. Actual tables and plots are loaded from the generated files in the `reports/` and `images/` folders.*

## Project objectives

- Measure the historical 30-day hospital readmission rate.
- Identify patient and encounter groups associated with higher readmission rates.
- Explore relationships between prior hospital utilization, length of stay, diagnoses, and readmission.
- Compare interpretable baseline models with a tuned machine-learning model.
- Present cohort-level findings and an illustrative relative-risk estimate in a dashboard.

## Dataset

**Source:** [UCI Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999+2008)

- 101,766 encounters from 130 US hospitals.
- Each row represents one hospital encounter; patients can have multiple encounters.
- The target `readmitted_30_days` is 1 when the source readmission value is `<30`, and 0 otherwise.
- The data is historical and reflects US hospital practice from 1999–2008.

## Repository structure

```text
hospital-readmission-analytics/
├── app/
│   └── streamlit_app.py          # Cohort dashboard, risk scorer, model report
├── data/
│   ├── raw/                      # Original UCI CSV files
│   └── processed/                # Cleaned and engineered dataset
├── images/                       # Generated project charts
├── models/
│   └── readmission_model.joblib  # Saved model bundle
├── notebooks/
│   ├── 01_eda.ipynb              # Exploratory data analysis
│   ├── 02_statistics.ipynb       # Statistical tests
│   └── 03_modeling.ipynb         # Model exploration
├── reports/                      # Metrics, validation and fairness outputs
├── sql/
│   ├── schema.sql                # PostgreSQL table definition
│   ├── data_quality.sql          # Data-quality checks
│   ├── analytics.sql             # Core business queries
│   └── advanced_analytics.sql    # Advanced SQL analysis
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── load_to_postgres.py
│   ├── train_model.py
│   ├── scoring.py
│   └── make_figures.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Tools and technologies

- **Python:** pandas, NumPy, scikit-learn, SciPy, Matplotlib, Seaborn, Plotly, joblib
- **Database:** PostgreSQL, SQL, SQLAlchemy
- **Machine learning:** Logistic Regression, HistGradientBoosting, grouped cross-validation, calibration
- **Dashboard:** Streamlit
- **Analysis:** Jupyter Notebook
- **Version control:** Git and GitHub

## Methodology

1. **Data cleaning:** Handle the source missing-value marker, remove highly incomplete and near-constant columns, preserve meaningful `None` categories for tests not performed, and create the 30-day target.
2. **Feature engineering:** Group ICD-9 diagnoses into broad categories and create age, diagnosis-count, medication-count, prior-inpatient, length-of-stay, and high-utilization features.
3. **SQL analysis:** Load the encounter data into PostgreSQL, run data-quality checks, and answer 25 analytical/business questions using aggregations, joins, subqueries, CTEs, and window functions.
4. **Exploratory and statistical analysis:** Examine cohort patterns and use chi-square and Mann–Whitney U tests to assess associations.
5. **Model development:** Split by patient rather than encounter to prevent the same patient appearing in both training and test sets. Preprocessing is fitted within the model pipeline; threshold selection and calibration use training-only out-of-fold predictions.
6. **Dashboard:** Explore cohort metrics, inspect model evaluation outputs, and try the illustrative risk scorer.

## Selected findings

The following descriptive figures are calculated on the full cleaned encounter dataset unless otherwise stated:

| Measure | Result |
|---|---:|
| Total encounters | 101,766 |
| Overall 30-day readmission rate | 11.16% |
| Readmission rate for encounters with 2+ prior inpatient visits | 21.40% |
| High-utilization cohort readmission rate | 18.93% |
| Average length of stay | 4.40 days |

The final patient-level modeling run excludes 2,423 encounters associated with death/hospice discharge before modeling. On its held-out test set, the tuned and calibrated HistGradientBoosting model achieved **ROC-AUC 0.667**, **precision 0.194**, **recall 0.471**, and **F1 0.275**. These modest results are reported transparently; the model is a demonstration, not a clinical prediction product.

## Getting started

### 1. Requirements

- Python 3.11 or later
- PostgreSQL (optional for the Python dashboard/model workflow, required for the SQL database work)
- Git

### 2. Clone and install dependencies

```bash
git clone https://github.com/Pintu-KumarNITW/hospital-readmission-analytics.git
cd hospital-readmission-analytics

python -m venv venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows Command Prompt**
```cmd
venv\Scripts\activate.bat
```

**macOS/Linux**
```bash
source venv/bin/activate
```

Install packages:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Prepare the data

Run the cleaning and feature-engineering scripts in order:

```bash
python src/data_cleaning.py
python src/feature_engineering.py
```

These scripts read the raw CSV from `data/raw/` and create/update `data/processed/diabetes_clean.csv`.

### 4. Load the data into PostgreSQL (for SQL analysis)

Create a PostgreSQL database named `healthcare` and ensure the connection settings match the defaults below, or set the corresponding environment variables:

- `PGHOST` (default: `localhost`)
- `PGPORT` (default: `5432`)
- `PGDATABASE` (default: `healthcare`)
- `PGUSER` (default: `postgres`)
- `PGPASSWORD` (default: `postgres`)

Then load the processed CSV:

```bash
python src/load_to_postgres.py
```

The loader creates/replaces the `encounters` table and prints a row-count/readmission-rate check. **Note:** the loader creates the table from the CSV schema; `sql/schema.sql` is the documented SQL table definition and should not be run immediately before the loader, because the loader replaces the table.

Run the SQL scripts against the `healthcare` database using your PostgreSQL client:

```bash
psql -h localhost -p 5432 -U postgres -d healthcare -f sql/data_quality.sql
psql -h localhost -p 5432 -U postgres -d healthcare -f sql/analytics.sql
psql -h localhost -p 5432 -U postgres -d healthcare -f sql/advanced_analytics.sql
```

Adjust the host, port, username, or database name if your PostgreSQL setup differs.

### 5. Train the model

```bash
python src/train_model.py
```

The default model is HistGradientBoosting. The script creates/updates the saved model in `models/` and evaluation outputs in `reports/` and `images/`. Training includes grouped patient-level splitting and cross-validation and can take several minutes.

Optional XGBoost model:

```bash
pip install xgboost
python src/train_model.py --model xgboost
```

### 6. Run the tests

After preparing the processed dataset and training the model:

```bash
python tests/test_pipeline.py
```

The tests check feature consistency, patient-level split separation, target leakage exclusions, diagnosis grouping, and the scoring workflow. The end-to-end scoring test requires the saved model bundle.

### 7. Launch the dashboard

```bash
streamlit run app/streamlit_app.py
```

Streamlit prints a local URL (normally http://localhost:8501). Open it in your browser.

### 8. Regenerate figures (optional)

```bash
python src/make_figures.py
```

## Limitations and responsible use

- The dataset is observational and historical; associations do not establish causation.
- The data represents US hospitals from 1999–2008, so findings may not generalize to current hospitals or other healthcare systems.
- Model performance is modest and false positives are expected.
- The risk scorer is illustrative and depends on historical data patterns. It is not a diagnosis, clinical recommendation, or substitute for professional judgment.
- Any real-world use would require external and prospective validation, clinical review, fairness assessment, privacy/security controls, and ongoing monitoring.

## Future improvements

- Validate the approach on more recent and geographically diverse hospital data.
- Add temporal validation when suitable encounter dates are available.
- Improve diagnosis grouping and investigate additional clinically relevant features.
- Evaluate fairness and calibration across patient subgroups.
- Assess operating thresholds using the real-world costs of false negatives and false positives.

## Author

Personal project by **Pintu Kumar**.

- GitHub: [Pintu-KumarNITW](https://github.com/Pintu-KumarNITW)
