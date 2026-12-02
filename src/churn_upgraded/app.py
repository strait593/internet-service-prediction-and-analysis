from __future__ import annotations
import html
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

REQUIRED_FEATURES = (
    "is_tv_subscriber",
    "is_movie_package_subscriber",
    "subscription_age",
    "bill_avg",
    "remaining_contract",
    "service_failure_count",
    "download_avg",
    "upload_avg",
    "download_over_limit",
)
MODEL_FILES = {
    "Gradient Boosting": "gradient_boosting.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest Classifier": "random_forest.pkl",
}
FEATURE_LABELS = {
    "is_tv_subscriber": "TV subscriber",
    "is_movie_package_subscriber": "Movie package",
    "subscription_age": "Subscription age",
    "bill_avg": "Average bill",
    "remaining_contract": "Contract remaining",
    "service_failure_count": "Service failures",
    "download_avg": "Download usage",
    "upload_avg": "Upload usage",
    "download_over_limit": "Over-limit downloads",
}
RECOMMENDATIONS = {
    "remaining_contract": (
        "Reach out before renewal",
        "Offer a timely plan review or a flexible renewal to customers approaching the end of their contract.",
    ),
    "download_avg": (
        "Match plans to usage",
        "Check whether speed, reliability, and the customer’s current plan match their actual download needs.",
    ),
    "upload_avg": (
        "Review connection needs",
        "Ask whether the current service still fits the customer’s work and home routines.",
    ),
    "bill_avg": (
        "Make value visible",
        "Review billing for avoidable surprises and offer a plan comparison before customers consider switching.",
    ),
    "service_failure_count": (
        "Resolve recurring issues",
        "Prioritize proactive support for customers with repeated service failures, then confirm the fix worked.",
    ),
    "download_over_limit": (
        "Reduce usage surprises",
        "Explain usage limits clearly and offer an appropriate data option to customers frequently exceeding them.",
    ),
    "subscription_age": (
        "Refresh the relationship",
        "Use relevant onboarding or loyalty check-ins to understand what the customer needs now.",
    ),
    "is_tv_subscriber": (
        "Review the service bundle",
        "Check whether the current bundle still reflects the customer’s preferences and perceived value.",
    ),
    "is_movie_package_subscriber": (
        "Review the service bundle",
        "Check whether the current bundle still reflects the customer’s preferences and perceived value.",
    ),
}


@st.cache_resource
def load_model(model_name: str):
    model_path = MODELS_DIR / MODEL_FILES[model_name]
    with model_path.open("rb") as model_file:
        if model_file.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{model_path.name} is a Git LFS pointer, not a downloaded model.")
        model_file.seek(0)
        return pickle.load(model_file)


def predict_churn_probability(model, features: pd.DataFrame) -> float:
    churn_class = np.flatnonzero(np.asarray(model.classes_) == 1)
    if len(churn_class) != 1:
        raise ValueError("The selected model does not expose a probability for churn class 1.")
    return float(model.predict_proba(features)[0, churn_class[0]])


def get_feature_importance(model) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importance = np.asarray(model.feature_importances_, dtype=float)
    else:
        coefficients = model.steps[-1][1].coef_
        importance = np.abs(np.asarray(coefficients, dtype=float)).reshape(-1)

    importance = importance / importance.sum() * 100
    return (
        pd.DataFrame(
            {
                "Feature": [FEATURE_LABELS[feature] for feature in model.feature_names_in_],
                "Importance": importance,
                "feature_name": model.feature_names_in_,
            }
        )
        .sort_values("Importance", ascending=True)
        .reset_index(drop=True)
    )


def render_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            color-scheme: light;
            --ink: #172a3a;
            --muted: #4c5f6c;
            --teal: #126a6e;
            --line: #dce5e6;
            --text-color: #172a3a;
            --background-color: #f5f8f7;
            --secondary-background-color: #ffffff;
            --primary-color: #126a6e;
        }
        .stApp {
            background: #f5f8f7 !important;
            color: #172a3a !important;
            color-scheme: light;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stSidebar"] {
            --text-color: #172a3a !important;
            --background-color: #f5f8f7 !important;
            --secondary-background-color: #ffffff !important;
            --primary-color: #126a6e !important;
            color: #172a3a !important;
        }
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] h4,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p {
            color: #172a3a !important;
        }
        [data-testid="stSidebar"] {
            background: #ffffff !important;
            border-right: 1px solid var(--line);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
        [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #172a3a !important;
        }
        [role="dialog"] {
            background: #ffffff !important;
            color: #172a3a !important;
        }
        [role="dialog"] [data-testid="stMarkdownContainer"],
        [role="dialog"] [data-testid="stMarkdownContainer"] p,
        [role="dialog"] [data-testid="stWidgetLabel"],
        [role="dialog"] [data-testid="stWidgetLabel"] p {
            color: #172a3a !important;
        }
        [data-testid="stAlertContentSuccess"] [data-testid="stMarkdownContainer"],
        [data-testid="stAlertContentSuccess"] [data-testid="stMarkdownContainer"] p {
            color: #ffffff !important;
        }
        [role="dialog"] input,
        [role="dialog"] [data-baseweb="select"] > div {
            background: #ffffff !important;
            color: #172a3a !important;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 18px 20px;
            box-shadow: 0 5px 18px rgba(24, 46, 57, .035);
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricValue"],
        [data-testid="stMetricDelta"] {
            color: #172a3a !important;
        }
        .stApp button,
        .stApp [role="button"] {
            background: #ffffff !important;
            color: #172a3a !important;
            border: 1px solid #526775 !important;
        }
        .stApp button *,
        .stApp [role="button"] * {
            color: #172a3a !important;
        }
        .stApp button:hover,
        .stApp button:focus,
        .stApp [role="button"]:hover,
        .stApp [role="button"]:focus {
            background: #eef3f3 !important;
            color: #172a3a !important;
            border-color: #263b49 !important;
        }
        [data-testid="stDataFrame"],
        [data-testid="stDataFrame"] [role="grid"],
        [data-testid="stDataFrame"] [role="row"],
        [data-testid="stDataFrame"] [role="gridcell"],
        [data-testid="stDataFrame"] [role="columnheader"] {
            color: #172a3a !important;
            background-color: #ffffff !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: var(--muted) !important;
            font-size: .9rem;
            line-height: 1.55;
        }
        .hero {
            border-radius: 22px;
            padding: 35px 38px;
            margin: 4px 0 24px;
            background: linear-gradient(115deg, #123746 0%, #176b70 70%, #20958c 100%);
            color: #ffffff;
            position: relative;
            overflow: hidden;
        }
        .hero:after {
            content: '';
            position: absolute;
            width: 250px;
            height: 250px;
            border: 1px solid rgba(255,255,255,.16);
            border-radius: 50%;
            right: -40px;
            top: -100px;
            box-shadow: 0 0 0 28px rgba(255,255,255,.04), 0 0 0 58px rgba(255,255,255,.035);
        }
        .hero .hero-kicker {
            color: #c8efea !important;
            text-transform: uppercase;
            letter-spacing: .1em;
            font-size: .85rem;
            font-weight: 700;
        }
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] .hero h1 {
            color: #ffffff !important;
            font-size: clamp(2rem, 3.2vw, 2.8rem);
            margin: 8px 0 10px;
        }
        [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] .hero p {
            color: #f0f8f7 !important;
            font-size: 1.08rem;
            max-width: 720px;
            margin: 0;
            line-height: 1.7;
        }
        .section-note {
            color: var(--muted);
            font-size: 1rem;
            margin-top: -6px;
            margin-bottom: 18px;
        }
        .insight-card {
            background: #ffffff;
            color: var(--ink);
            border: 1px solid var(--line);
            border-radius: 14px;
            padding: 18px 20px;
            min-height: 128px;
            margin-bottom: 12px;
        }
        .insight-card .eyebrow {
            color: var(--teal) !important;
            font-weight: 700;
            font-size: .85rem;
            text-transform: uppercase;
            letter-spacing: .06em;
        }
        .insight-card h3 {
            color: var(--ink) !important;
            font-size: 1.12rem;
            margin: 8px 0 6px;
        }
        .insight-card p {
            color: #435665 !important;
            font-size: 1rem;
            margin: 0;
            line-height: 1.6;
        }
        .classification-card {
            border-radius: 16px;
            padding: 20px 24px;
            border: 1px solid var(--line);
            margin: 8px 0 20px;
        }
        .classification-card.high {
            background: #fff1ee;
            border-color: #e8b6ac;
        }
        .classification-card.low {
            background: #eaf5f1;
            border-color: #b6d8cb;
        }
        .classification-card .eyebrow {
            color: #425865 !important;
            font-size: .82rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: .08em;
        }
        .classification-card h2 {
            color: #172a3a !important;
            margin: 6px 0;
        }
        .classification-card p {
            color: #435665 !important;
            margin: 0;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_welcome() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="hero-kicker">Customer intelligence · Retention</div>
          <h1>Understand churn, one customer at a time.</h1>
          <p>Enter a customer’s service details to estimate their churn risk, see the model’s
          classification, and identify practical follow-up actions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    with left:
        st.markdown(
            '<div class="insight-card"><div class="eyebrow">01 · Add details</div>'
            "<h3>Describe the customer’s service</h3>"
            "<p>Use the form in the popup to enter subscription, billing, and usage features.</p></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="insight-card"><div class="eyebrow">02 · Get a result</div>'
            "<h3>Review risk and next steps</h3>"
            "<p>Receive a churn-risk classification and probability, plus retention ideas to consider.</p></div>",
            unsafe_allow_html=True,
        )
    st.caption(
        "Predictions are estimates from a machine-learning model, not guarantees of future customer behavior."
    )


@st.dialog("Customer details", width="large", on_dismiss="rerun")
def customer_details_dialog(model_name: str, threshold: float) -> None:
    st.write("Enter the customer’s current service details. Use the same units as your source system.")
    previous_result = st.session_state.get("customer_result", {})
    previous_features = previous_result.get("features", {})

    with st.form("customer_details_form"):
        reference = st.text_input(
            "Customer name or reference (optional)",
            value=previous_result.get("reference", ""),
        )

        service_column, package_column = st.columns(2)
        tv_subscriber = service_column.selectbox(
            "TV subscriber",
            ("No", "Yes"),
            index=int(previous_features.get("is_tv_subscriber", 0)),
        )
        movie_subscriber = package_column.selectbox(
            "Movie package subscriber",
            ("No", "Yes"),
            index=int(previous_features.get("is_movie_package_subscriber", 0)),
        )

        age_column, bill_column, contract_column = st.columns(3)
        subscription_age = age_column.number_input(
            "Subscription age",
            min_value=0.0,
            max_value=20.0,
            value=float(previous_features.get("subscription_age", 2.45)),
            step=0.1,
        )
        bill_average = bill_column.number_input(
            "Average bill",
            min_value=0.0,
            max_value=500.0,
            value=float(previous_features.get("bill_avg", 19.0)),
            step=1.0,
        )
        remaining_contract = contract_column.number_input(
            "Contract remaining",
            min_value=0.0,
            max_value=10.0,
            value=float(previous_features.get("remaining_contract", 0.5)),
            step=0.1,
        )

        failures_column, download_column, upload_column = st.columns(3)
        service_failures = failures_column.number_input(
            "Service failure count",
            min_value=0,
            max_value=50,
            value=int(previous_features.get("service_failure_count", 0)),
            step=1,
        )
        download_average = download_column.number_input(
            "Average download usage",
            min_value=0.0,
            max_value=5000.0,
            value=float(previous_features.get("download_avg", 27.8)),
            step=1.0,
        )
        upload_average = upload_column.number_input(
            "Average upload usage",
            min_value=0.0,
            max_value=1000.0,
            value=float(previous_features.get("upload_avg", 2.1)),
            step=0.1,
        )
        over_limit = st.number_input(
            "Over-limit download count",
            min_value=0,
            max_value=20,
            value=int(previous_features.get("download_over_limit", 0)),
            step=1,
        )
        submitted = st.form_submit_button(
            "Classify customer",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return

    feature_values = {
        "is_tv_subscriber": int(tv_subscriber == "Yes"),
        "is_movie_package_subscriber": int(movie_subscriber == "Yes"),
        "subscription_age": subscription_age,
        "bill_avg": bill_average,
        "remaining_contract": remaining_contract,
        "service_failure_count": service_failures,
        "download_avg": download_average,
        "upload_avg": upload_average,
        "download_over_limit": over_limit,
    }
    features = pd.DataFrame([feature_values], columns=REQUIRED_FEATURES)

    try:
        model = load_model(model_name)
        probability = predict_churn_probability(model, features)
    except (OSError, pickle.UnpicklingError, ValueError) as error:
        st.error(f"Could not classify this customer: {error}")
        return

    st.session_state["customer_result"] = {
        "reference": reference.strip() or "Customer",
        "features": feature_values,
        "probability": probability,
        "threshold": threshold,
        "classification": "Higher churn risk" if probability >= threshold else "Lower churn risk",
        "model_name": model_name,
    }
    result = st.session_state["customer_result"]
    st.success(f"Classification: {result['classification']}")
    st.metric("Estimated churn probability", f"{probability:.1%}")
    st.progress(probability, text=f"Churn probability · {probability:.1%}")
    st.caption(
        f"Classification uses a {threshold:.0%} threshold. Close this popup to see the full assessment and recommendations."
    )


def render_customer_result(result: dict) -> None:
    probability = result["probability"]
    is_high_risk = probability >= result["threshold"]
    risk_class = "high" if is_high_risk else "low"
    reference = html.escape(result["reference"])
    st.markdown(
        f"""
        <div class="classification-card {risk_class}">
          <div class="eyebrow">Classification for {reference}</div>
          <h2>{result["classification"]}</h2>
          <p>Estimated churn probability: <strong>{probability:.1%}</strong>.
          The selected classification threshold is {result["threshold"]:.0%}.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_columns = st.columns(3)
    metric_columns[0].metric("Churn probability", f"{probability:.1%}")
    metric_columns[1].metric("Classification threshold", f"{result['threshold']:.0%}")
    metric_columns[2].metric("Model used", result["model_name"])

    probability_data = pd.DataFrame(
        {
            "Outcome": ["Churn", "Stay"],
            "Probability": [probability, 1 - probability],
        }
    )
    chart = px.bar(
        probability_data,
        x="Probability",
        y="Outcome",
        orientation="h",
        color="Outcome",
        color_discrete_map={"Churn": "#cf655c", "Stay": "#167c80"},
        text=probability_data["Probability"].map(lambda value: f"{value:.1%}"),
    )
    chart.update_traces(textposition="inside", insidetextanchor="middle")
    chart.update_layout(
        height=180,
        margin=dict(l=8, r=8, t=8, b=8),
        font=dict(family="Arial, sans-serif", size=14, color="#263b49"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        xaxis_title="Estimated probability",
        yaxis_title="",
    )
    chart.update_xaxes(range=[0, 1], tickformat=".0%", gridcolor="#edf1f1")
    st.plotly_chart(chart, width="stretch")
    st.caption("A lower-risk classification does not mean churn is impossible; use this score as a guide for follow-up.")

    st.markdown("#### Customer profile")
    profile = pd.DataFrame(
        [
            {
                "Feature": FEATURE_LABELS[feature],
                "Value": (
                    ("Yes" if value == 1 else "No")
                    if feature in ("is_tv_subscriber", "is_movie_package_subscriber")
                    else f"{value:g}"
                ),
            }
            for feature, value in result["features"].items()
        ]
    )
    st.dataframe(profile, width="stretch", hide_index=True)


def render_customer_insights(result: dict) -> None:
    model = load_model(result["model_name"])
    importance = get_feature_importance(model)
    top_features = importance.nlargest(3, "Importance")["feature_name"].tolist()

    st.subheader("Insights & retention actions")
    st.caption(
        "Feature importance describes the model overall; it does not prove what caused an individual customer’s risk."
    )
    importance_chart = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        text=importance["Importance"].map(lambda value: f"{value:.1f}%"),
        color_discrete_sequence=["#167c80"],
    )
    importance_chart.update_traces(textposition="outside", cliponaxis=False)
    importance_chart.update_layout(
        height=360,
        margin=dict(l=8, r=50, t=10, b=8),
        font=dict(family="Arial, sans-serif", size=14, color="#263b49"),
        plot_bgcolor="white",
        paper_bgcolor="white",
        xaxis_title="Relative model importance",
        yaxis_title="",
        showlegend=False,
    )
    importance_chart.update_xaxes(gridcolor="#edf1f1", ticksuffix="%")
    st.markdown("#### What signals matter to this model?")
    st.plotly_chart(importance_chart, width="stretch")

    features = result["features"]
    customer_signals = []
    if features["service_failure_count"] > 0:
        customer_signals.append("service_failure_count")
    if features["download_over_limit"] > 0:
        customer_signals.append("download_over_limit")
    if features["remaining_contract"] <= 0.5:
        customer_signals.append("remaining_contract")
    if not customer_signals:
        customer_signals = top_features

    st.markdown("#### Recommended next moves")
    recommendation_features = customer_signals[:3]
    recommendation_columns = st.columns(len(recommendation_features))
    for index, feature in enumerate(recommendation_features):
        title, recommendation = RECOMMENDATIONS[feature]
        with recommendation_columns[index]:
            st.markdown(
                f'<div class="insight-card"><div class="eyebrow">Priority {index + 1} · '
                f'{FEATURE_LABELS[feature]}</div><h3>{title}</h3><p>{recommendation}</p></div>',
                unsafe_allow_html=True,
            )

    if result["classification"] == "Higher churn risk":
        st.warning(
            "Consider a timely, customer-first conversation. Confirm the customer’s needs before choosing an offer."
        )
    else:
        st.info("This customer is below the selected risk threshold. Continue standard support and monitor for changes.")


def run_dashboard() -> None:
    st.set_page_config(
        page_title="Customer Churn Analytics",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    render_styles()

    st.sidebar.markdown("## Customer churn")
    st.sidebar.caption("Assess one customer at a time.")
    st.sidebar.markdown("### Scoring options")
    model_name = st.sidebar.selectbox("Prediction model", list(MODEL_FILES))
    threshold_percent = st.sidebar.slider(
        "Classify as higher risk from",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        format="%.0f%%",
    )
    threshold = threshold_percent / 100
    st.sidebar.caption("The classification threshold can be adjusted for your team’s follow-up capacity.")

    render_welcome()
    button_label = (
        "Classify another customer"
        if "customer_result" in st.session_state
        else "Enter customer details"
    )
    if st.button(button_label, type="primary", width="stretch"):
        customer_details_dialog(model_name, threshold)

    result = st.session_state.get("customer_result")
    if result is not None:
        st.divider()
        render_customer_result(result)
        st.divider()
        render_customer_insights(result)


run_dashboard()
