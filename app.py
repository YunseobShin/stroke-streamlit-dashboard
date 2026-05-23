import altair as alt
import pandas as pd
import streamlit as st
from scipy import stats


REQUIRED_COLUMNS = {"y_true", "pred_prob", "split"}
NUMERIC_PROFILE_COLUMNS = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"]
CATEGORICAL_PROFILE_COLUMNS = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]


st.set_page_config(
    page_title="Stroke Model Dashboard",
    page_icon="M",
    layout="wide",
)


@st.cache_data
def load_csv(uploaded_file) -> pd.DataFrame:
    return pd.read_csv(uploaded_file)


def safe_div(numer: float, denom: float) -> float:
    return float(numer) / float(denom) if denom else 0.0


def calc_metrics(df: pd.DataFrame, threshold: float) -> dict:
    y_true = df["y_true"].astype(int)
    y_prob = df["pred_prob"].astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    precision = safe_div(tp, tp + fp)
    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(2 * precision * sensitivity, precision + sensitivity)

    return {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
    }


@st.cache_data
def build_threshold_curve(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for value in range(101):
        threshold = value / 100
        metrics = calc_metrics(df, threshold)
        rows.append(
            {
                "threshold": threshold,
                "f1": metrics["f1"],
                "sensitivity": metrics["sensitivity"],
                "precision": metrics["precision"],
                "specificity": metrics["specificity"],
                "false_negative": metrics["fn"],
                "false_positive": metrics["fp"],
            }
        )
    return pd.DataFrame(rows)


def metric_card(column, label: str, value: str, help_text: str) -> None:
    column.metric(label, value)
    column.caption(help_text)


def make_probability_chart(df: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(opacity=0.75)
        .encode(
            x=alt.X("pred_prob:Q", bin=alt.Bin(maxbins=24), title="Predicted probability"),
            y=alt.Y("count()", title="Rows"),
            color=alt.Color("split:N", title="Split"),
            tooltip=[alt.Tooltip("split:N"), alt.Tooltip("count()", title="Rows")],
        )
        .properties(height=320)
    )


def make_confusion_heatmap(metrics: dict) -> alt.Chart:
    cm_df = pd.DataFrame(
        [
            {"Actual": "0", "Predicted": "0", "Count": metrics["tn"]},
            {"Actual": "0", "Predicted": "1", "Count": metrics["fp"]},
            {"Actual": "1", "Predicted": "0", "Count": metrics["fn"]},
            {"Actual": "1", "Predicted": "1", "Count": metrics["tp"]},
        ]
    )
    return (
        alt.Chart(cm_df)
        .mark_rect(cornerRadius=4)
        .encode(
            x=alt.X("Predicted:N", title="Predicted"),
            y=alt.Y("Actual:N", title="Actual"),
            color=alt.Color("Count:Q", scale=alt.Scale(scheme="reds"), title="Count"),
            tooltip=["Actual", "Predicted", "Count"],
        )
        .properties(height=280)
    )


def make_curve_chart(curve_df: pd.DataFrame, metric_name: str, threshold: float) -> alt.Chart:
    line = (
        alt.Chart(curve_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("threshold:Q", title="Threshold", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y(f"{metric_name}:Q", title=metric_name),
            tooltip=["threshold", metric_name],
        )
        .properties(height=320)
    )
    rule = (
        alt.Chart(pd.DataFrame({"threshold": [threshold]}))
        .mark_rule(color="#444", strokeDash=[6, 6])
        .encode(x="threshold:Q")
    )
    return line + rule


def summarize_numeric(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        fn_values = pd.to_numeric(df.loc[df["cohort"] == "false negative", feature], errors="coerce").dropna()
        tp_values = pd.to_numeric(df.loc[df["cohort"] == "true positive", feature], errors="coerce").dropna()
        if fn_values.empty or tp_values.empty:
            continue
        rows.append(
            {
                "feature": feature,
                "false_negative_median": fn_values.median(),
                "true_positive_median": tp_values.median(),
                "median_gap_tp_minus_fn": tp_values.median() - fn_values.median(),
                "p_value": stats.mannwhitneyu(fn_values, tp_values, alternative="two-sided").pvalue,
            }
        )
    return pd.DataFrame(rows).sort_values("p_value", na_position="last") if rows else pd.DataFrame()


def summarize_categorical(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        sub = df.loc[df[feature].notna(), [feature, "cohort"]].copy()
        if sub.empty:
            continue
        table = pd.crosstab(sub[feature].astype(str), sub["cohort"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        p_value = stats.chi2_contingency(table)[1]
        rows.append({"feature": feature, "p_value": p_value})
    return pd.DataFrame(rows).sort_values("p_value", na_position="last") if rows else pd.DataFrame()


st.title("Stroke Model Validation Dashboard")
st.caption("Upload validation results to inspect probability distributions, threshold tradeoffs, and error cohorts.")

with st.sidebar:
    st.header("Data")
    result_file = st.file_uploader("Result CSV", type=["csv"])
    feature_file = st.file_uploader("Feature importance CSV", type=["csv"])

if result_file is None:
    st.info("Upload a result CSV to open the dashboard.")
    st.caption("Required columns: y_true, pred_prob, split")
    st.stop()

df = load_csv(result_file)
missing_columns = REQUIRED_COLUMNS - set(df.columns)
if missing_columns:
    st.error(f"Missing required columns: {', '.join(sorted(missing_columns))}")
    st.stop()

df = df.copy()
df["y_true"] = pd.to_numeric(df["y_true"], errors="coerce")
df["pred_prob"] = pd.to_numeric(df["pred_prob"], errors="coerce")
df = df.dropna(subset=["y_true", "pred_prob", "split"])
df["y_true"] = df["y_true"].astype(int)
df["pred_prob"] = df["pred_prob"].clip(0, 1)

overall_samples = len(df)
overall_positive_rate = float(df["y_true"].mean()) if overall_samples else 0.0
overall_mean_prob = float(df["pred_prob"].mean()) if overall_samples else 0.0

tab_overview, tab_threshold, tab_xai, tab_error = st.tabs(["Overview", "Threshold Lab", "xAI", "Error Lab"])

with tab_overview:
    c1, c2, c3 = st.columns(3)
    metric_card(c1, "Rows", f"{overall_samples:,}", "Rows available after validation.")
    metric_card(c2, "Positive rate", f"{overall_positive_rate:.2%}", "Share of rows with y_true = 1.")
    metric_card(c3, "Mean probability", f"{overall_mean_prob:.4f}", "Average model prediction.")

    st.subheader("Predicted Probability Distribution")
    st.altair_chart(make_probability_chart(df), use_container_width=True)
    st.dataframe(df["split"].value_counts().rename_axis("split").reset_index(name="rows"), hide_index=True)

with tab_threshold:
    split_options = ["All"] + sorted(df["split"].dropna().astype(str).unique().tolist())
    split_choice = st.selectbox("Evaluation split", options=split_options)
    threshold = st.slider("Threshold", 0.0, 1.0, 0.5, 0.01)
    st.session_state["current_threshold"] = threshold

    scope_df = df if split_choice == "All" else df[df["split"].astype(str) == split_choice]
    metrics = calc_metrics(scope_df, threshold)

    m1, m2, m3, m4 = st.columns(4)
    metric_card(m1, "F1", f'{metrics["f1"]:.4f}', "Balance between precision and sensitivity.")
    metric_card(m2, "Sensitivity", f'{metrics["sensitivity"]:.4f}', "Recall for positive cases.")
    metric_card(m3, "Precision", f'{metrics["precision"]:.4f}', "Correct share among positive predictions.")
    metric_card(m4, "Specificity", f'{metrics["specificity"]:.4f}', "Correct share among negative cases.")

    a1, a2 = st.columns(2)
    metric_card(a1, "False negatives", f'{metrics["fn"]:,}', "Positive cases predicted below threshold.")
    metric_card(a2, "False positives", f'{metrics["fp"]:,}', "Negative cases predicted above threshold.")

    st.altair_chart(make_confusion_heatmap(metrics), use_container_width=True)

    metric_name = st.selectbox(
        "Curve metric",
        options=["f1", "sensitivity", "precision", "specificity", "false_negative", "false_positive"],
    )
    st.altair_chart(make_curve_chart(build_threshold_curve(scope_df), metric_name, threshold), use_container_width=True)

with tab_xai:
    if feature_file is None:
        st.info("Upload feature importance CSV to view xAI summary.")
    else:
        fi = load_csv(feature_file)
        if {"feature", "importance"}.issubset(fi.columns):
            top_fi = fi[["feature", "importance"]].dropna().sort_values("importance", ascending=False).head(20)
            st.altair_chart(
                alt.Chart(top_fi)
                .mark_bar()
                .encode(
                    x=alt.X("importance:Q", title="Importance"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", "importance"],
                )
                .properties(height=420),
                use_container_width=True,
            )
            st.dataframe(top_fi, hide_index=True)
        else:
            st.error("Feature importance CSV must include feature and importance columns.")

with tab_error:
    threshold = float(st.session_state.get("current_threshold", 0.5))
    split_options = ["All"] + sorted(df["split"].dropna().astype(str).unique().tolist())
    error_split = st.selectbox("Error split", options=split_options, key="error_split")
    error_df = df if error_split == "All" else df[df["split"].astype(str) == error_split]

    ext = error_df.copy()
    ext["y_pred"] = (ext["pred_prob"] >= threshold).astype(int)
    ext["error_type"] = pd.NA
    ext.loc[(ext["y_true"] == 1) & (ext["y_pred"] == 0), "error_type"] = "false negative"
    ext.loc[(ext["y_true"] == 0) & (ext["y_pred"] == 1), "error_type"] = "false positive"

    c1, c2 = st.columns(2)
    metric_card(c1, "False negatives", f'{(ext["error_type"] == "false negative").sum():,}', "Missed positive cases.")
    metric_card(c2, "False positives", f'{(ext["error_type"] == "false positive").sum():,}', "Incorrect positive alerts.")

    selected_error = st.radio("Error type", options=["false negative", "false positive"], horizontal=True)
    selected_errors = ext[ext["error_type"] == selected_error].copy()
    if selected_errors.empty:
        st.info("No rows match the selected error type.")
    else:
        selected_errors["abs_gap"] = (selected_errors["pred_prob"] - threshold).abs()
        display_columns = [
            "id",
            *CATEGORICAL_PROFILE_COLUMNS,
            *NUMERIC_PROFILE_COLUMNS,
            "y_true",
            "pred_prob",
            "y_pred",
            "error_type",
            "abs_gap",
        ]
        display_columns = [column for column in display_columns if column in selected_errors.columns]
        st.dataframe(selected_errors.sort_values("abs_gap")[display_columns], hide_index=True)

    stroke_df = ext[ext["y_true"] == 1].copy()
    stroke_df["cohort"] = pd.NA
    stroke_df.loc[stroke_df["y_pred"] == 0, "cohort"] = "false negative"
    stroke_df.loc[stroke_df["y_pred"] == 1, "cohort"] = "true positive"
    stroke_df = stroke_df[stroke_df["cohort"].notna()]

    if stroke_df["cohort"].nunique() == 2:
        st.subheader("False Negative vs True Positive Profile")
        numeric_features = [column for column in NUMERIC_PROFILE_COLUMNS if column in stroke_df.columns]
        categorical_features = [column for column in CATEGORICAL_PROFILE_COLUMNS if column in stroke_df.columns]

        numeric_summary = summarize_numeric(stroke_df, numeric_features)
        categorical_summary = summarize_categorical(stroke_df, categorical_features)

        if not numeric_summary.empty:
            st.dataframe(numeric_summary, hide_index=True)
        if not categorical_summary.empty:
            st.dataframe(categorical_summary, hide_index=True)

with st.sidebar:
    st.header("Status")
    st.success("CSV loaded")
    st.write(f"Rows: `{len(df):,}`")
    st.write(f"Splits: `{', '.join(map(str, df['split'].dropna().unique()))}`")
