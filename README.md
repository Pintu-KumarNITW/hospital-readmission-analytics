# Healthcare Patient Readmission Analytics

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-17-336791)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-orange)

An end-to-end analysis of 101,766 historical hospital encounters (diabetes patients, 130 US hospitals, 1999–2008), covering SQL analytics, Python EDA, hypothesis testing, and explainable classifiers.

> Historical encounters only — this is not a clinical decision-making system and it gives no medical advice.

## Project contents

- `data/raw/`: UCI diabetes hospital encounter data and ID mappings
- `data/processed/`: cleaned encounter data
- `sql/`: PostgreSQL schema, data-quality checks, and 25 analytics questions
- `src/`: Python cleaning, feature engineering, training, scoring, and visualization scripts
- `notebooks/`: EDA, statistical testing, and modeling notebooks
- `models/`: trained readmission model
- `reports/`: model metrics, comparison, cross-validation, leakage, and fairness reports
- `images/`: project charts
- `app/`: Streamlit dashboard and risk scorer
- `tests/`: pipeline tests

## Results at a glance

- Overall 30-day readmission rate: **11.16%**
- Highest-risk simple rule (2+ prior inpatient stays): **21.40%**
- High-utilization cohort readmission rate: **18.93%**
- Best model ROC-AUC: approximately **0.67**
- SQL business questions: **25**

## Methods

1. Data cleaning and feature engineering
2. PostgreSQL schema, quality checks, and analytical queries
3. Exploratory data analysis
4. Chi-square and Mann–Whitney statistical tests
5. Patient-level train/test split, grouped cross-validation, calibration, and model evaluation
6. Streamlit dashboard and relative-risk scorer

## How to run

Requirements: Python 3.11+, PostgreSQL (or Docker).

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python src/data_cleaning.py
python src/feature_engineering.py
python src/train_model.py
python tests/test_pipeline.py
streamlit run app/streamlit_app.py
```

Run the SQL scripts in `sql/` against the PostgreSQL database after creating the schema and loading the data.

## Limitations

- Observational data supports association, not causal claims.
- The dataset covers US hospitals from 1999–2008; current generalization is unknown.
- No date column is available for temporal validation.
- Model discrimination is modest (ROC-AUC around 0.67).
- This project is for analytical/educational use only, not clinical decisions.

## Dataset

UCI Diabetes 130-US Hospitals for Years 1999–2008:
https://archive.ics.uci.edu/dataset/296/diabetes+130+us+hospitals+for+years+1999+2008

## Author

Personal project repository.
