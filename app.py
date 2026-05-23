from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from scipy import stats


BASE_DIR = Path(__file__).resolve().parent
RESULT_PATH = BASE_DIR / "data" / "streamlit" / "oof_cv_result.csv"
FEATURE_IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"


st.set_page_config(
    page_title="의료 AI 모델 결과 대시보드",
    page_icon="🩺",
    layout="wide",
)


@st.cache_data
def load_results(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_feature_importance(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def safe_div(numer: float, denom: float) -> float:
    return float(numer) / float(denom) if denom else 0.0


def calc_metrics(df: pd.DataFrame, threshold: float) -> dict:
    y_true = df["y_true"].astype(int).to_numpy()
    y_prob = df["pred_prob"].astype(float).to_numpy()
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
        "threshold": threshold,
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
    for i in range(101):
        threshold = i / 100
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


def metric_card(col, label: str, value: str, help_text: str):
    col.metric(label, value)
    col.caption(help_text)


def make_prob_histogram(df: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(df)
        .mark_bar(opacity=0.75)
        .encode(
            x=alt.X("pred_prob:Q", bin=alt.Bin(maxbins=24), title="pred_prob"),
            y=alt.Y("count()", title="count"),
            color=alt.Color("split:N", title="split"),
            tooltip=[alt.Tooltip("split:N", title="split"), alt.Tooltip("count()", title="count")],
        )
        .properties(height=320)
    )


def make_confusion_heatmap(tp: int, tn: int, fp: int, fn: int) -> alt.Chart:
    cm_df = pd.DataFrame(
        [
            {"Actual": "0", "Predicted": "0", "Count": tn},
            {"Actual": "0", "Predicted": "1", "Count": fp},
            {"Actual": "1", "Predicted": "0", "Count": fn},
            {"Actual": "1", "Predicted": "1", "Count": tp},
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
    base = (
        alt.Chart(curve_df)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("threshold:Q", title="threshold", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y(f"{metric_name}:Q", title=metric_name),
            tooltip=["threshold", metric_name],
        )
        .properties(height=320)
    )
    rule = alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(color="#444", strokeDash=[6, 6]).encode(
        x="threshold:Q"
    )
    return base + rule


def mannwhitney_pvalue(a: pd.Series, b: pd.Series) -> float:
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    try:
        return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def chi2_pvalue(df: pd.DataFrame, feature: str) -> float:
    ct = pd.crosstab(df[feature].fillna("Missing"), df["cohort"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return float("nan")
    try:
        return float(stats.chi2_contingency(ct)[1])
    except Exception:
        return float("nan")


def summarize_numeric(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        fn_vals = pd.to_numeric(df.loc[df["cohort"] == "false negative", feature], errors="coerce").dropna()
        tp_vals = pd.to_numeric(df.loc[df["cohort"] == "true positive", feature], errors="coerce").dropna()
        if len(fn_vals) == 0 or len(tp_vals) == 0:
            continue
        rows.append(
            {
                "feature": feature,
                "fn_mean": fn_vals.mean(),
                "tp_mean": tp_vals.mean(),
                "fn_median": fn_vals.median(),
                "tp_median": tp_vals.median(),
                "mean_gap(tp-fn)": tp_vals.mean() - fn_vals.mean(),
                "median_gap(tp-fn)": tp_vals.median() - fn_vals.median(),
                "p_value": mannwhitney_pvalue(fn_vals, tp_vals),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value", na_position="last")


def summarize_categorical(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        sub = df.loc[df[feature].notna(), [feature, "cohort"]].copy()
        if sub.empty:
            continue
        ct = pd.crosstab(sub[feature].astype(str), sub["cohort"])
        if ct.shape[1] < 2:
            continue
        fn_col = "false negative" if "false negative" in ct.columns else ct.columns[0]
        tp_col = "true positive" if "true positive" in ct.columns else ct.columns[-1]
        fn_top = ct[fn_col].idxmax()
        tp_top = ct[tp_col].idxmax()
        fn_share = safe_div(ct.loc[fn_top, fn_col], ct[fn_col].sum())
        tp_share = safe_div(ct.loc[tp_top, tp_col], ct[tp_col].sum())
        rows.append(
            {
                "feature": feature,
                "fn_top_category": fn_top,
                "fn_top_share": fn_share,
                "tp_top_category": tp_top,
                "tp_top_share": tp_share,
                "p_value": chi2_pvalue(sub, feature),
            }
        )
    return pd.DataFrame(rows).sort_values("p_value", na_position="last")


st.title("의료 AI 모델 결과 대시보드")
st.caption("`outputs/oof_cv_result.csv`를 읽어 지금까지의 CV 결과와 외부 검증 결과를 확인합니다.")

uploaded_result = st.sidebar.file_uploader("Upload result CSV", type=["csv"])
if uploaded_result is not None:
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_bytes(uploaded_result.getvalue())

if not RESULT_PATH.exists():
    st.error(f"결과 파일을 찾지 못했습니다: {RESULT_PATH}")
    st.stop()

df = load_results(str(RESULT_PATH))
required_cols = {"y_true", "pred_prob", "split"}
missing_cols = required_cols - set(df.columns)
if missing_cols:
    st.error(f"필수 컬럼이 없습니다: {', '.join(sorted(missing_cols))}")
    st.stop()

overall_samples = len(df)
overall_positive_rate = float(df["y_true"].mean()) if len(df) else 0.0
overall_mean_prob = float(df["pred_prob"].mean()) if len(df) else 0.0

tab_overview, tab_threshold, tab_xai, tab_error = st.tabs(["Overview", "Threshold Lab", "xAI", "Error Lab"])

with tab_overview:
    st.subheader("Overview")
    c1, c2, c3 = st.columns(3)
    metric_card(c1, "전체 샘플 수", f"{overall_samples:,}", "읽어들인 전체 행 수입니다.")
    metric_card(c2, "양성 비율", f"{overall_positive_rate:.2%}", "뇌졸중 양성 레이블의 비율입니다.")
    metric_card(c3, "평균 예측 확률", f"{overall_mean_prob:.4f}", "모델이 평균적으로 양성에 얼마나 가까운지 보여줍니다.")

    st.markdown("### 예측 확률 분포")
    st.altair_chart(make_prob_histogram(df), use_container_width=True)

    split_counts = df["split"].value_counts().rename_axis("split").reset_index(name="rows")
    st.dataframe(split_counts, width="stretch", hide_index=True)
    st.caption("훈련 구간 OOF와 외부 검증 샘플이 함께 들어 있습니다.")

with tab_threshold:
    st.subheader("Threshold Lab")
    split_choice = st.selectbox("평가 구간", options=["external_test", "train_oof", "전체"], index=0)
    threshold = st.slider("threshold", 0.00, 1.00, 0.50, 0.01, key="threshold_slider")
    st.session_state["current_threshold"] = threshold

    scope_df = df.copy() if split_choice == "전체" else df[df["split"] == split_choice].copy()
    current = calc_metrics(scope_df, threshold)

    m1, m2, m3, m4 = st.columns(4)
    metric_card(m1, "F1", f'{current["f1"]:.4f}', "정밀도와 민감도의 균형입니다.")
    metric_card(m2, "민감도", f'{current["sensitivity"]:.4f}', "뇌졸중 환자를 얼마나 잘 찾았는지입니다.")
    metric_card(m3, "정밀도", f'{current["precision"]:.4f}', "양성이라고 예측한 것 중 맞은 비율입니다.")
    metric_card(m4, "특이도", f'{current["specificity"]:.4f}', "음성을 음성으로 잘 보낸 비율입니다.")

    a1, a2 = st.columns(2)
    metric_card(a1, "false negative", f'{current["fn"]:,}', f"뇌졸중환자를 놓친 케이스가 {current['fn']:,}건이에요.")
    metric_card(a2, "false positive", f'{current["fp"]:,}', f"뇌졸중이 아닌데 양성으로 본 케이스가 {current['fp']:,}건이에요.")

    st.altair_chart(make_confusion_heatmap(current["tp"], current["tn"], current["fp"], current["fn"]), use_container_width=True)

    cm_df = pd.DataFrame(
        [[current["tn"], current["fp"]], [current["fn"], current["tp"]]],
        index=["Actual 0", "Actual 1"],
        columns=["Pred 0", "Pred 1"],
    )
    st.dataframe(cm_df, width="stretch")

    st.markdown("### 임계치별 지표 변화")
    metric_name = st.selectbox(
        "라인차트 지표",
        options=["f1", "sensitivity", "precision", "specificity", "false_negative", "false_positive"],
        index=0,
    )
    curve_df = build_threshold_curve(scope_df)
    st.altair_chart(make_curve_chart(curve_df, metric_name, threshold), use_container_width=True)
    st.caption("슬라이더를 움직이면 지표 카드와 혼동행렬이 즉시 바뀌고, 아래 차트에서는 선택한 지표의 전체 임계치 흐름을 볼 수 있습니다.")

with tab_xai:
    st.subheader("xAI")
    if FEATURE_IMPORTANCE_PATH.exists():
        fi = load_feature_importance(str(FEATURE_IMPORTANCE_PATH))
        if {"feature", "importance"}.issubset(fi.columns):
            top_fi = (
                fi.loc[:, ["feature", "importance"]]
                .dropna()
                .sort_values("importance", ascending=False)
                .head(20)
                .reset_index(drop=True)
            )
            st.caption("상위 20개 feature만 보여줍니다.")
            st.altair_chart(
                alt.Chart(top_fi)
                .mark_bar()
                .encode(
                    x=alt.X("importance:Q", title="importance"),
                    y=alt.Y("feature:N", sort="-x", title=None),
                    tooltip=["feature", "importance"],
                    color=alt.value("#d94b4b"),
                )
                .properties(height=420),
                use_container_width=True,
            )
            st.dataframe(top_fi, width="stretch", hide_index=True)
        else:
            st.info("feature_importance.csv가 필요합니다")
    else:
        st.info("feature_importance.csv가 필요합니다")

with tab_error:
    st.subheader("Error Lab")
    threshold = float(st.session_state.get("current_threshold", 0.5))
    st.caption(f"현재 threshold: {threshold:.2f}")

    external_df = df[df["split"] == "external_test"].copy()
    if external_df.empty:
        st.info("external test 데이터가 없습니다.")
    else:
        ext = external_df.copy()
        ext["y_true"] = ext["y_true"].astype(int)
        ext["y_prob"] = ext["pred_prob"].astype(float)
        ext["y_pred"] = (ext["y_prob"] >= threshold).astype(int)
        ext["error_type"] = pd.NA
        ext.loc[(ext["y_true"] == 1) & (ext["y_pred"] == 0), "error_type"] = "false negative"
        ext.loc[(ext["y_true"] == 0) & (ext["y_pred"] == 1), "error_type"] = "false positive"

        fn_count = int((ext["error_type"] == "false negative").sum())
        fp_count = int((ext["error_type"] == "false positive").sum())

        c1, c2 = st.columns(2)
        metric_card(c1, "false negative", f"{fn_count:,}", f"뇌졸중환자를 놓친 케이스가 {fn_count:,}건이에요.")
        metric_card(c2, "false positive", f"{fp_count:,}", f"뇌졸중이 아닌데 양성으로 본 케이스가 {fp_count:,}건이에요.")

        error_type = st.radio("오류 유형", options=["false negative", "false positive"], horizontal=True)
        sort_mode = st.radio("정렬 방식", options=["threshold 근처 먼저", "threshold에서 먼 순"], horizontal=True)

        error_df = ext[ext["error_type"] == error_type].copy()
        if error_df.empty:
            st.info("선택한 오류 유형에 해당하는 사례가 없습니다.")
        else:
            error_df["abs_gap"] = (error_df["y_prob"] - threshold).abs()
            if error_type == "false negative":
                error_df["miss_margin"] = threshold - error_df["y_prob"]
            else:
                error_df["miss_margin"] = error_df["y_prob"] - threshold

            ascending = sort_mode == "threshold 근처 먼저"
            error_df = error_df.sort_values(["abs_gap", "y_prob"], ascending=[ascending, ascending])

            base_cols = [
                "id",
                "gender",
                "age",
                "hypertension",
                "heart_disease",
                "ever_married",
                "work_type",
                "Residence_type",
                "avg_glucose_level",
                "bmi",
                "smoking_status",
                "stroke",
                "y_true",
                "y_prob",
                "y_pred",
                "error_type",
                "abs_gap",
            ]
            display_cols = [c for c in base_cols if c in error_df.columns]
            st.dataframe(error_df[display_cols].reset_index(drop=True), width="stretch", hide_index=True)
            st.caption("external test에서만 보여주며, threshold에 가까운 사례부터 볼 수 있습니다.")

        st.markdown("### 매크로 분석: 놓친 뇌졸중 vs 맞힌 뇌졸중")
        stroke_df = ext[ext["y_true"] == 1].copy()
        stroke_df["cohort"] = pd.NA
        stroke_df.loc[stroke_df["y_pred"] == 0, "cohort"] = "false negative"
        stroke_df.loc[stroke_df["y_pred"] == 1, "cohort"] = "true positive"
        stroke_df = stroke_df[stroke_df["cohort"].notna()].copy()

        fn_stroke = stroke_df[stroke_df["cohort"] == "false negative"].copy()
        tp_stroke = stroke_df[stroke_df["cohort"] == "true positive"].copy()

        if fn_stroke.empty or tp_stroke.empty:
            st.info("두 집단이 모두 있어야 통계 비교가 가능합니다.")
        else:
            c1, c2, c3 = st.columns(3)
            metric_card(c1, "놓친 뇌졸중", f"{len(fn_stroke):,}", "실제 뇌졸중인데 threshold 아래로 내려간 사례입니다.")
            metric_card(c2, "맞힌 뇌졸중", f"{len(tp_stroke):,}", "실제 뇌졸중인데 threshold 위로 올라간 사례입니다.")
            metric_card(c3, "평균 확률 차이", f"{tp_stroke['y_prob'].mean() - fn_stroke['y_prob'].mean():.4f}", "맞힌 집단이 더 높은 확률을 받았는지 확인합니다.")

            numeric_features = [c for c in ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease"] if c in stroke_df.columns]
            numeric_summary = []
            for feature in numeric_features:
                fn_vals = pd.to_numeric(fn_stroke[feature], errors="coerce").dropna()
                tp_vals = pd.to_numeric(tp_stroke[feature], errors="coerce").dropna()
                if len(fn_vals) == 0 or len(tp_vals) == 0:
                    continue
                try:
                    p_value = float(stats.mannwhitneyu(fn_vals, tp_vals, alternative="two-sided").pvalue)
                except Exception:
                    p_value = float("nan")
                numeric_summary.append(
                    {
                        "feature": feature,
                        "false_negative median": fn_vals.median(),
                        "true_positive median": tp_vals.median(),
                        "median gap(tp-fn)": tp_vals.median() - fn_vals.median(),
                        "false_negative mean": fn_vals.mean(),
                        "true_positive mean": tp_vals.mean(),
                        "p_value": p_value,
                    }
                )

            numeric_summary_df = pd.DataFrame(numeric_summary).sort_values("p_value", na_position="last")
            st.markdown("#### 숫자형 변수 비교")
            st.dataframe(numeric_summary_df, width="stretch", hide_index=True)

            categorical_features = [c for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"] if c in stroke_df.columns]
            categorical_summary = []
            for feature in categorical_features:
                sub = stroke_df.loc[stroke_df[feature].notna(), [feature, "cohort"]].copy()
                if sub.empty:
                    continue
                ct = pd.crosstab(sub[feature].astype(str), sub["cohort"])
                if ct.shape[1] < 2:
                    continue
                fn_col = "false negative" if "false negative" in ct.columns else ct.columns[0]
                tp_col = "true positive" if "true positive" in ct.columns else ct.columns[-1]
                fn_top = ct[fn_col].idxmax()
                tp_top = ct[tp_col].idxmax()
                fn_share = safe_div(ct.loc[fn_top, fn_col], ct[fn_col].sum())
                tp_share = safe_div(ct.loc[tp_top, tp_col], ct[tp_col].sum())
                try:
                    p_value = float(stats.chi2_contingency(ct)[1])
                except Exception:
                    p_value = float("nan")
                categorical_summary.append(
                    {
                        "feature": feature,
                        "false_negative top category": fn_top,
                        "false_negative top share": fn_share,
                        "true_positive top category": tp_top,
                        "true_positive top share": tp_share,
                        "p_value": p_value,
                    }
                )

            categorical_summary_df = pd.DataFrame(categorical_summary).sort_values("p_value", na_position="last")
            st.markdown("#### 범주형 변수 비교")
            st.dataframe(categorical_summary_df, width="stretch", hide_index=True)

            if categorical_features:
                selected_cat = st.selectbox("범주형 변수 자세히 보기", options=categorical_features)
                view_df = stroke_df.loc[stroke_df[selected_cat].notna(), [selected_cat, "cohort"]].copy()
                view_df[selected_cat] = view_df[selected_cat].astype(str)
                chart_df = (
                    view_df.groupby([selected_cat, "cohort"])
                    .size()
                    .reset_index(name="count")
                )
                chart_df["share"] = chart_df.groupby("cohort")["count"].transform(lambda s: s / s.sum() if s.sum() else 0)
                st.altair_chart(
                    alt.Chart(chart_df)
                    .mark_bar()
                    .encode(
                        x=alt.X(f"{selected_cat}:N", title=selected_cat),
                        y=alt.Y("share:Q", title="share"),
                        color=alt.Color("cohort:N", title="cohort"),
                        tooltip=[selected_cat, "cohort", "count", alt.Tooltip("share:Q", format=".2%")],
                    )
                    .properties(height=300),
                    use_container_width=True,
                )

            if not numeric_summary_df.empty:
                top_numeric = numeric_summary_df.sort_values("p_value").head(3)["feature"].tolist()
                st.caption(
                    f"가장 차이가 크게 보이는 숫자형 변수는 {', '.join(top_numeric)}입니다. "
                    "이 값들은 원인이라고 단정하지 않고, 놓친 사례와 맞힌 사례의 분포 차이를 보여주는 참고 신호로 보시면 됩니다."
                )

with st.sidebar:
    st.header("상태")
    st.success("결과 파일을 성공적으로 불러왔습니다.")
    st.write(f"파일: `{RESULT_PATH}`")
    st.write(f"행 수: {len(df):,}")
    st.write(f"split 종류: {', '.join(map(str, df['split'].dropna().unique()))}")
