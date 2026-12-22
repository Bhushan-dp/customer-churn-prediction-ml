
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Customer Churn Decision Support",
    page_icon="📊",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "customer_churn_calibrated_model.pkl"
METADATA_PATH = BASE_DIR / "project_metadata.json"


# ==========================================================
# 2. LOAD MODEL AND METADATA
# ==========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    model = load_model()
    metadata = load_metadata()

    PREDICTOR_COLUMNS = metadata["predictor_columns"]
    THRESHOLD = float(metadata["selected_threshold"])

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support predict_proba."
        )

    # Read high-risk cutoff from metadata
    HIGH_RISK_CUTOFF = 0.60

    high_band = metadata.get(
        "risk_bands", {}
    ).get("high_risk", ">= 0.6")

    match = re.search(
        r"\d+(?:\.\d+)?",
        str(high_band)
    )

    if match:
        HIGH_RISK_CUTOFF = float(match.group())

    if HIGH_RISK_CUTOFF <= THRESHOLD:
        raise ValueError(
            "High-risk cutoff must be greater than "
            "the selected prediction threshold."
        )

except Exception as error:
    st.error(
        f"Unable to load model or metadata: {error}"
    )
    st.stop()


# ==========================================================
# 3. APPLICATION HEADER
# ==========================================================

st.title(
    "📊 AI-Powered Customer Churn Prediction"
)

st.caption(
    "Intelligent Decision Support Platform | IntelliServe India"
)

st.write(
    "Predict customer churn, identify customers at risk "
    "and support data-driven customer retention decisions."
)

st.divider()


# ==========================================================
# 4. SIDEBAR NAVIGATION
# ==========================================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a page",
    [
        "Dashboard",
        "Upload & Predict",
        "Customer Churn Overview",
        "High-Risk Customers",
        "Retention Strategy",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.metric(
    "Prediction Threshold",
    f"{THRESHOLD:.2f}"
)

st.sidebar.metric(
    "High-Risk Cutoff",
    f"{HIGH_RISK_CUTOFF:.2f}"
)

st.sidebar.caption(
    f"Model: {metadata.get('selected_candidate_model', 'N/A')}"
)


# ==========================================================
# 5. HELPER FUNCTIONS
# ==========================================================

def get_numeric_value(row, column):

    if column not in row.index:
        return np.nan

    return pd.to_numeric(
        pd.Series([row[column]]),
        errors="coerce"
    ).iloc[0]


def calculate_risk(probability):

    if probability < THRESHOLD:
        return "Low"

    elif probability < HIGH_RISK_CUTOFF:
        return "Medium"

    else:
        return "High"


def generate_recommendations(row):

    recommendations = []

    days_inactive = get_numeric_value(
        row,
        "Days_Since_Last_Activity"
    )

    satisfaction = get_numeric_value(
        row,
        "Satisfaction_Score"
    )

    support_tickets = get_numeric_value(
        row,
        "Support_Tickets_90D"
    )

    payment_failures = get_numeric_value(
        row,
        "Payment_Failures_90D"
    )

    if (
        pd.notna(days_inactive)
        and days_inactive > 25
    ):
        recommendations.append(
            "Customer inactivity: Launch a re-engagement campaign."
        )

    if (
        pd.notna(satisfaction)
        and satisfaction < 3
    ):
        recommendations.append(
            "Low satisfaction: Arrange a customer feedback call."
        )

    if (
        pd.notna(support_tickets)
        and support_tickets >= 3
    ):
        recommendations.append(
            "Support issues: Review complaints and resolve pending tickets."
        )

    if (
        pd.notna(payment_failures)
        and payment_failures >= 2
    ):
        recommendations.append(
            "Payment difficulties: Contact the customer to resolve payment issues."
        )

    if not recommendations:
        recommendations.append(
            "General engagement: Continue regular communication and monitor activity."
        )

    return recommendations


# ==========================================================
# 6. PREDICTION FUNCTION
# ==========================================================

def make_predictions(customer_data):

    missing_columns = [
        column
        for column in PREDICTOR_COLUMNS
        if column not in customer_data.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required predictor columns: "
            + ", ".join(missing_columns)
        )

    # Use exactly the predictor columns used during training
    input_data = customer_data[
        PREDICTOR_COLUMNS
    ].copy()

    probabilities_all = model.predict_proba(
        input_data
    )

    classes = list(model.classes_)

    positive_class_index = next(
        (
            index
            for index, value in enumerate(classes)
            if value == 1 or value == "1"
        ),
        None
    )

    if positive_class_index is None:
        raise ValueError(
            f"Could not identify the positive churn class. "
            f"Model classes: {classes}"
        )

    probabilities = probabilities_all[
        :, positive_class_index
    ]

    results = customer_data.copy()

    results["Churn_Probability"] = probabilities

    results["Predicted_Churn"] = (
        probabilities >= THRESHOLD
    ).astype(int)

    results["Risk_Level"] = [
        calculate_risk(probability)
        for probability in probabilities
    ]

    recommendation_lists = [
        generate_recommendations(row)
        for _, row in input_data.iterrows()
    ]

    results["Retention_Recommendation"] = [
        " | ".join(items)
        for items in recommendation_lists
    ]

    return results


def get_predictions():

    return st.session_state.get(
        "predictions",
        None
    )


# ==========================================================
# 7. DASHBOARD
# ==========================================================

if page == "Dashboard":

    st.header("Business Dashboard")

    predictions = get_predictions()

    if predictions is None:

        st.info(
            "Upload your customer dataset under Upload & Predict "
            "to view customer-level analytics."
        )

    else:

        total = len(predictions)

        churn_count = int(
            predictions["Predicted_Churn"].sum()
        )

        no_churn_count = total - churn_count

        churn_rate = (
            churn_count / total * 100
            if total > 0 else 0
        )

        high_count = int(
            (predictions["Risk_Level"] == "High").sum()
        )

        medium_count = int(
            (predictions["Risk_Level"] == "Medium").sum()
        )

        low_count = int(
            (predictions["Risk_Level"] == "Low").sum()
        )

        st.subheader("Customer Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Total Customers",
            f"{total:,}"
        )

        col2.metric(
            "Predicted Churn",
            f"{churn_count:,}"
        )

        col3.metric(
            "Predicted Churn Rate",
            f"{churn_rate:.2f}%"
        )

        col4.metric(
            "High-Risk Customers",
            f"{high_count:,}"
        )

        st.divider()

        st.subheader("Prediction Distribution")

        left, right = st.columns(2)

        with left:

            prediction_chart = pd.DataFrame({
                "Prediction": [
                    "Predicted No Churn",
                    "Predicted Churn"
                ],
                "Customers": [
                    no_churn_count,
                    churn_count
                ]
            }).set_index("Prediction")

            st.bar_chart(prediction_chart)

        with right:

            risk_chart = pd.DataFrame({
                "Risk Level": [
                    "Low",
                    "Medium",
                    "High"
                ],
                "Customers": [
                    low_count,
                    medium_count,
                    high_count
                ]
            }).set_index("Risk Level")

            st.bar_chart(risk_chart)

        st.divider()

        st.subheader("Average Churn Probability")

        average_probability = predictions[
            "Churn_Probability"
        ].mean()

        st.metric(
            "Average Probability",
            f"{average_probability:.2%}"
        )

        st.progress(
            float(
                np.clip(
                    average_probability,
                    0,
                    1
                )
            )
        )

        st.caption(
            "Average model-estimated probability, "
            "not the observed churn rate."
        )


# ==========================================================
# 8. UPLOAD AND PREDICT
# ==========================================================

elif page == "Upload & Predict":

    st.header("Upload Customer Dataset")

    st.write(
        "Upload a CSV or Excel file containing all required "
        "predictor columns."
    )

    uploaded_file = st.file_uploader(
        "Choose customer dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                customer_data = pd.read_csv(
                    uploaded_file
                )

            else:

                customer_data = pd.read_excel(
                    uploaded_file
                )

            st.subheader("Uploaded Dataset")

            st.write(
                f"Total records: {len(customer_data):,}"
            )

            st.dataframe(
                customer_data.head(10),
                use_container_width=True
            )

            missing_columns = [
                column
                for column in PREDICTOR_COLUMNS
                if column not in customer_data.columns
            ]

            if missing_columns:

                st.error(
                    "The following required columns are missing: "
                    + ", ".join(missing_columns)
                )

            else:

                st.success(
                    "All required predictor columns are available."
                )

                if st.button(
                    "Generate Churn Predictions",
                    type="primary"
                ):

                    with st.spinner(
                        "Generating customer predictions..."
                    ):

                        results = make_predictions(
                            customer_data
                        )

                        st.session_state[
                            "predictions"
                        ] = results

                    st.success(
                        "Predictions generated successfully!"
                    )

        except Exception as error:

            st.error(
                f"Unable to process uploaded file: {error}"
            )

    predictions = get_predictions()

    if predictions is not None:

        st.divider()

        st.subheader("Prediction Results")

        st.dataframe(
            predictions,
            use_container_width=True
        )

        csv_data = predictions.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction Report",
            data=csv_data,
            file_name="customer_churn_prediction_report.csv",
            mime="text/csv"
        )


# ==========================================================
# 9. CUSTOMER CHURN OVERVIEW
# ==========================================================

elif page == "Customer Churn Overview":

    st.header("Customer Churn Overview")

    predictions = get_predictions()

    if predictions is None:

        st.info(
            "Generate predictions first under Upload & Predict."
        )

    else:

        total = len(predictions)

        churn_count = int(
            predictions["Predicted_Churn"].sum()
        )

        no_churn_count = total - churn_count

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Customers",
            f"{total:,}"
        )

        col2.metric(
            "Predicted Churn",
            f"{churn_count:,}"
        )

        col3.metric(
            "Predicted No Churn",
            f"{no_churn_count:,}"
        )

        st.subheader(
            "Churn Prediction Distribution"
        )

        prediction_chart = pd.DataFrame({
            "Customer Group": [
                "Predicted Churn",
                "Predicted No Churn"
            ],
            "Customer Count": [
                churn_count,
                no_churn_count
            ]
        })

        st.bar_chart(
            prediction_chart,
            x="Customer Group",
            y="Customer Count"
        )

        # --------------------------------------------------
        # CORRECTED CHURN PROBABILITY DISTRIBUTION
        # --------------------------------------------------

        st.subheader(
            "Churn Probability Distribution"
        )

        probability = pd.to_numeric(
            predictions["Churn_Probability"],
            errors="coerce"
        ).dropna()

        probability_counts = pd.DataFrame({
            "Probability Range": [
                "0.00 - 0.20",
                "0.20 - 0.40",
                "0.40 - 0.60",
                "0.60 - 0.80",
                "0.80 - 1.00"
            ],
            "Customer Count": [
                int(
                    (
                        (probability >= 0.00)
                        & (probability < 0.20)
                    ).sum()
                ),
                int(
                    (
                        (probability >= 0.20)
                        & (probability < 0.40)
                    ).sum()
                ),
                int(
                    (
                        (probability >= 0.40)
                        & (probability < 0.60)
                    ).sum()
                ),
                int(
                    (
                        (probability >= 0.60)
                        & (probability < 0.80)
                    ).sum()
                ),
                int(
                    (
                        (probability >= 0.80)
                        & (probability <= 1.00)
                    ).sum()
                )
            ]
        })

        st.bar_chart(
            probability_counts,
            x="Probability Range",
            y="Customer Count"
        )

        st.caption(
            "Customers are grouped by their estimated churn probability."
        )

        # --------------------------------------------------
        # RISK DISTRIBUTION
        # --------------------------------------------------

        st.subheader("Risk Level Distribution")

        risk_counts = (
            predictions["Risk_Level"]
            .value_counts()
            .reindex(
                ["Low", "Medium", "High"],
                fill_value=0
            )
        )

        risk_chart = pd.DataFrame({
            "Risk Level": risk_counts.index,
            "Customer Count": risk_counts.values
        })

        st.bar_chart(
            risk_chart,
            x="Risk Level",
            y="Customer Count"
        )


# ==========================================================
# 10. HIGH-RISK CUSTOMERS
# ==========================================================

elif page == "High-Risk Customers":

    st.header(
        "High-Risk Customer Identification"
    )

    predictions = get_predictions()

    if predictions is None:

        st.info(
            "Generate predictions first under Upload & Predict."
        )

    else:

        high_risk = predictions[
            predictions["Risk_Level"] == "High"
        ].copy()

        high_risk = high_risk.sort_values(
            "Churn_Probability",
            ascending=False
        )

        st.metric(
            "High-Risk Customers",
            f"{len(high_risk):,}"
        )

        if high_risk.empty:

            st.success(
                "No customers currently fall into the High-Risk category."
            )

        else:

            st.warning(
                "These customers have a model-estimated churn "
                "probability at or above the high-risk cutoff."
            )

            preferred_columns = [
                "Customer_ID",
                "Churn_Probability",
                "Risk_Level",
                "Retention_Recommendation"
            ]

            display_columns = [
                column
                for column in preferred_columns
                if column in high_risk.columns
            ]

            st.dataframe(
                high_risk[display_columns],
                use_container_width=True
            )

            high_risk_csv = high_risk.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download High-Risk Customer List",
                data=high_risk_csv,
                file_name="high_risk_customers.csv",
                mime="text/csv"
            )


# ==========================================================
# 11. RETENTION STRATEGY DASHBOARD
# ==========================================================

elif page == "Retention Strategy":

    st.header(
        "Customer Retention Strategy"
    )

    predictions = get_predictions()

    if predictions is None:

        st.info(
            "Generate predictions first under Upload & Predict."
        )

    else:

        st.write(
            "Review the reasons for customer follow-up "
            "and suggested retention actions."
        )

        predictor_data = predictions[
            PREDICTOR_COLUMNS
        ]

        recommendation_lists = [
            generate_recommendations(row)
            for _, row in predictor_data.iterrows()
        ]

        strategy_data = predictions[
            [
                "Risk_Level",
                "Churn_Probability"
            ]
        ].copy()

        strategy_data["Recommendation"] = (
            recommendation_lists
        )

        strategy_data = strategy_data.explode(
            "Recommendation"
        )

        strategy_summary = (
            strategy_data
            .groupby("Recommendation")
            .size()
            .reset_index(name="Customer Count")
            .sort_values(
                "Customer Count",
                ascending=False
            )
        )

        st.subheader(
            "Retention Action Summary"
        )

        st.dataframe(
            strategy_summary,
            use_container_width=True,
            hide_index=True
        )

        st.subheader(
            "Recommended Retention Actions "
            "(Customers may have multiple recommendations)"
        )

        strategy_chart = strategy_summary.rename(
            columns={
                "Recommendation": "Retention Action"
            }
        )

        st.bar_chart(
            strategy_chart,
            x="Retention Action",
            y="Customer Count"
        )

        st.divider()

        st.subheader(
            "Customers Requiring Follow-up"
        )

        follow_up = predictions[
            predictions["Predicted_Churn"] == 1
        ].copy()

        follow_up = follow_up.sort_values(
            "Churn_Probability",
            ascending=False
        )

        st.write(
            f"Number of customers requiring follow-up: "
            f"{len(follow_up):,}"
        )

        preferred_columns = [
            "Customer_ID",
            "Churn_Probability",
            "Risk_Level",
            "Retention_Recommendation"
        ]

        display_columns = [
            column
            for column in preferred_columns
            if column in follow_up.columns
        ]

        st.dataframe(
            follow_up[display_columns],
            use_container_width=True
        )

        follow_up_csv = follow_up.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Retention Action List",
            data=follow_up_csv,
            file_name="customer_retention_action_list.csv",
            mime="text/csv"
        )

        st.caption(
            "Recommendations are rule-based suggestions based on "
            "available customer attributes. They are not "
            "automatically validated causal explanations of churn."
        )


# ==========================================================
# 12. MODEL INFORMATION
# ==========================================================

elif page == "Model Information":

    st.header("Model Information")

    st.write(
        "**Project:**",
        metadata.get("project", "N/A")
    )

    st.write(
        "**Organization:**",
        metadata.get("organization_context", "N/A")
    )

    st.write(
        "**Selected Model:**",
        metadata.get("selected_candidate_model", "N/A")
    )

    st.write(
        "**Target Variable:**",
        metadata.get("target", "N/A")
    )

    st.write(
        "**Selected Prediction Threshold:**",
        THRESHOLD
    )

    st.write(
        "**High-Risk Cutoff:**",
        HIGH_RISK_CUTOFF
    )

    st.subheader("Predictor Columns")

    st.write(
        PREDICTOR_COLUMNS
    )

    st.subheader("Excluded Predictors")

    st.write(
        metadata.get("excluded_predictors", [])
    )

    st.subheader("Final Test Metrics")

    metrics = metadata.get(
        "final_test_metrics",
        {}
    )

    if metrics:

        metric_table = pd.DataFrame(
            list(metrics.items()),
            columns=["Metric", "Value"]
        )

        st.dataframe(
            metric_table,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No model metrics found in metadata."
        )


# ==========================================================
# 13. FOOTER
# ==========================================================

st.divider()

st.caption(
    "MCA Final Project | AI-Powered Customer Churn Prediction "
    "and Intelligent Decision Support Platform"
)
