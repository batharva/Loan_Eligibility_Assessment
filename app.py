from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler


DATA_PATH = Path(__file__).with_name("loan_approval_data.csv")
TARGET = "Loan_Approved"
CATEGORICAL_FEATURES = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]
NUMERIC_FEATURES = [
    "Applicant_Income",
    "Coapplicant_Income",
    "Age",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
]
REQUIRED_COLUMNS = [
    "Applicant_ID",
    *NUMERIC_FEATURES[:2],
    "Employment_Status",
    "Age",
    "Marital_Status",
    "Dependents",
    "Credit_Score",
    "Existing_Loans",
    "DTI_Ratio",
    "Savings",
    "Collateral_Value",
    "Loan_Amount",
    "Loan_Term",
    "Loan_Purpose",
    "Property_Area",
    "Education_Level",
    "Gender",
    "Employer_Category",
    TARGET,
]

st.set_page_config(
    page_title="CreditWise | Loan Eligibility",
    page_icon="💳",
    layout="wide",
)


@st.cache_resource(show_spinner="Preparing the loan prediction model...")
def train_model(csv_path: str, modified_time: float):
    """Train the notebook's Gaussian Naive Bayes feature experiment."""
    del modified_time  # Included in the cache key so a changed CSV triggers retraining.

    source_data = pd.read_csv(csv_path)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in source_data.columns]
    if missing_columns:
        raise ValueError("CSV is missing columns: " + ", ".join(missing_columns))

    data = source_data[REQUIRED_COLUMNS].drop(columns=["Applicant_ID"]).copy()
    if data[TARGET].nunique(dropna=True) != 2:
        raise ValueError("Loan_Approved must contain exactly two target classes.")

    # Match the notebook's missing-value handling.
    numeric_imputer = SimpleImputer(strategy="mean")
    data[NUMERIC_FEATURES] = numeric_imputer.fit_transform(data[NUMERIC_FEATURES])

    categorical_columns = [*CATEGORICAL_FEATURES, "Education_Level", TARGET]
    categorical_imputer = SimpleImputer(strategy="most_frequent")
    data[categorical_columns] = categorical_imputer.fit_transform(data[categorical_columns])

    # Match the notebook's encoding choices.
    education_encoder = LabelEncoder()
    data["Education_Level"] = education_encoder.fit_transform(
        data["Education_Level"].astype(str)
    )

    target_encoder = LabelEncoder()
    data[TARGET] = target_encoder.fit_transform(data[TARGET].astype(str))

    one_hot_encoder = OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore",
    )
    encoded_values = one_hot_encoder.fit_transform(data[CATEGORICAL_FEATURES].astype(str))
    encoded_names = one_hot_encoder.get_feature_names_out(CATEGORICAL_FEATURES)
    encoded_data = pd.DataFrame(encoded_values, columns=encoded_names, index=data.index)
    data = pd.concat([data.drop(columns=CATEGORICAL_FEATURES), encoded_data], axis=1)

    # Match the notebook's later feature engineering experiment.
    data["DTI_Ratio_sq"] = data["DTI_Ratio"] ** 2
    data["Credit_Score_sq"] = data["Credit_Score"] ** 2
    X = data.drop(columns=[TARGET, "Credit_Score", "DTI_Ratio"])
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = GaussianNB()
    model.fit(X_train_scaled, y_train)
    test_accuracy = model.score(X_test_scaled, y_test)

    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": X.columns.tolist(),
        "target_encoder": target_encoder,
        "education_encoder": education_encoder,
        "one_hot_encoder": one_hot_encoder,
        "category_options": {
            column: sorted(data_value for data_value in source_data[column].dropna().astype(str).unique())
            for column in [*CATEGORICAL_FEATURES, "Education_Level"]
        },
        "numeric_defaults": {
            column: float(pd.to_numeric(source_data[column], errors="coerce").median())
            for column in NUMERIC_FEATURES
        },
        "test_accuracy": float(test_accuracy),
    }


st.title("💳 CreditWise Loan Eligibility")
st.write(
    "Explore a loan eligibility prediction based on the applicant information "
    "and machine learning workflow in this project."
)
st.caption(
    "Educational project demo. This prediction is not a financial decision or advice."
)

if not DATA_PATH.exists():
    st.error("The file `loan_approval_data.csv` must be in the same folder as `app.py`.")
    st.stop()

try:
    bundle = train_model(str(DATA_PATH), DATA_PATH.stat().st_mtime)
except Exception as error:
    st.error(f"The model could not be prepared from the CSV: {error}")
    st.stop()

with st.sidebar:
    st.subheader("Model details")
    st.write("**Algorithm:** Gaussian Naive Bayes")
    st.write("**Evaluation split:** 80% training / 20% test")
    st.metric("Saved workflow test accuracy", f"{bundle['test_accuracy']:.1%}")

st.subheader("Applicant details")
st.write("Enter the application details, then select **Predict eligibility**.")

with st.form("loan_application"):
    col1, col2, col3 = st.columns(3)

    with col1:
        applicant_income = st.number_input(
            "Applicant monthly income",
            min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Applicant_Income"]),
            step=1000.0,
        )
        coapplicant_income = st.number_input(
            "Co-applicant monthly income",
            min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Coapplicant_Income"]),
            step=1000.0,
        )
        employment_status = st.selectbox(
            "Employment status", bundle["category_options"]["Employment_Status"]
        )
        age = st.number_input(
            "Age", min_value=18, max_value=100,
            value=int(np.clip(round(bundle["numeric_defaults"]["Age"]), 18, 100)), step=1,
        )
        marital_status = st.selectbox(
            "Marital status", bundle["category_options"]["Marital_Status"]
        )
        dependents = st.number_input(
            "Number of dependents", min_value=0,
            value=max(0, int(round(bundle["numeric_defaults"]["Dependents"]))), step=1,
        )
        gender = st.selectbox("Gender", bundle["category_options"]["Gender"])

    with col2:
        credit_score = st.number_input(
            "Credit score", min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Credit_Score"]), step=1.0,
        )
        existing_loans = st.number_input(
            "Existing loans", min_value=0,
            value=max(0, int(round(bundle["numeric_defaults"]["Existing_Loans"]))), step=1,
        )
        dti_ratio = st.number_input(
            "Debt-to-income ratio", min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["DTI_Ratio"]),
            step=0.01, format="%.2f",
        )
        savings = st.number_input(
            "Savings", min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Savings"]), step=5000.0,
        )
        collateral_value = st.number_input(
            "Collateral value", min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Collateral_Value"]), step=5000.0,
        )
        education_level = st.selectbox(
            "Education level", bundle["category_options"]["Education_Level"]
        )
        employer_category = st.selectbox(
            "Employer category", bundle["category_options"]["Employer_Category"]
        )

    with col3:
        loan_amount = st.number_input(
            "Requested loan amount", min_value=0.0,
            value=max(0.0, bundle["numeric_defaults"]["Loan_Amount"]), step=10000.0,
        )
        loan_term = st.number_input(
            "Loan term (months)", min_value=1,
            value=max(1, int(round(bundle["numeric_defaults"]["Loan_Term"]))), step=1,
        )
        loan_purpose = st.selectbox(
            "Loan purpose", bundle["category_options"]["Loan_Purpose"]
        )
        property_area = st.selectbox(
            "Property area", bundle["category_options"]["Property_Area"]
        )

    submitted = st.form_submit_button(
        "Predict eligibility", type="primary", use_container_width=True
    )

if submitted:
    applicant = pd.DataFrame(
        [
            {
                "Applicant_Income": applicant_income,
                "Coapplicant_Income": coapplicant_income,
                "Employment_Status": employment_status,
                "Age": age,
                "Marital_Status": marital_status,
                "Dependents": dependents,
                "Credit_Score": credit_score,
                "Existing_Loans": existing_loans,
                "DTI_Ratio": dti_ratio,
                "Savings": savings,
                "Collateral_Value": collateral_value,
                "Loan_Amount": loan_amount,
                "Loan_Term": loan_term,
                "Loan_Purpose": loan_purpose,
                "Property_Area": property_area,
                "Education_Level": education_level,
                "Gender": gender,
                "Employer_Category": employer_category,
            }
        ]
    )

    applicant["Education_Level"] = bundle["education_encoder"].transform(
        applicant["Education_Level"].astype(str)
    )
    encoded_values = bundle["one_hot_encoder"].transform(
        applicant[CATEGORICAL_FEATURES].astype(str)
    )
    encoded_names = bundle["one_hot_encoder"].get_feature_names_out(CATEGORICAL_FEATURES)
    encoded_data = pd.DataFrame(encoded_values, columns=encoded_names, index=applicant.index)
    applicant = pd.concat([applicant.drop(columns=CATEGORICAL_FEATURES), encoded_data], axis=1)
    applicant["DTI_Ratio_sq"] = applicant["DTI_Ratio"] ** 2
    applicant["Credit_Score_sq"] = applicant["Credit_Score"] ** 2
    applicant = applicant.drop(columns=["Credit_Score", "DTI_Ratio"])
    applicant = applicant.reindex(columns=bundle["feature_columns"], fill_value=0)

    scaled_applicant = bundle["scaler"].transform(applicant)
    prediction = bundle["model"].predict(scaled_applicant)[0]
    probabilities = bundle["model"].predict_proba(scaled_applicant)[0]
    class_labels = bundle["target_encoder"].inverse_transform(
        bundle["model"].classes_.astype(int)
    )
    probability_by_label = dict(zip(class_labels, probabilities))
    predicted_label = bundle["target_encoder"].inverse_transform([int(prediction)])[0]

    st.subheader("Prediction")
    if str(predicted_label).strip().lower() in {"yes", "approved", "1", "true"}:
        st.success("Model prediction: **Approved**")
    else:
        st.warning("Model prediction: **Not approved**")

    prob_cols = st.columns(len(class_labels))
    for column, label in zip(prob_cols, class_labels):
        display_label = "Approved" if str(label).strip().lower() in {"yes", "approved", "1", "true"} else "Not approved"
        column.metric(display_label, f"{probability_by_label[label]:.1%}")
    st.caption("Class probabilities are model estimates, not guarantees of an outcome.")
