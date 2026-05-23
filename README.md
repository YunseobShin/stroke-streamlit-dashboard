# Stroke Prediction Streamlit Dashboard

Streamlit dashboard for reviewing stroke prediction validation results.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data

Data files and generated outputs are intentionally excluded from this repository.

Upload a CSV in the app sidebar with these required columns:

- `y_true`
- `pred_prob`
- `split`

Optional analysis tabs use patient-level columns such as `age`, `bmi`, `avg_glucose_level`, and categorical profile fields when present.
