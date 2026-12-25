import streamlit as st
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="CreditWise | Loan Eligibility",
    page_icon="💳",
    layout="wide",
)

st.title("💳 CreditWise Loan Eligibility")
st.caption("Loan approval prediction based on the model workflow in the project notebook.")
st.info(
    "This project demo provides a model prediction for educational purposes. "
    "It is not a credit decision or financial advice."
)

DATA_FILE = "loan_approval_data.csv"
CATEGORICAL_COLUMNS = [
    "Employment_Status",
    "Marital_Status",
    "Loan_Purpose",
    "Property_Area",
    "Gender",
    "Employer_Category",
]
REQUIRED_COLUMNS = [
    "Applicant_ID",
    "Applicant_Income",
    "Coapplicant_Income",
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
    "Loan_Approved",
]


@st.cache_resource(show_spinner="Training the model from the project CSV...")
def load_and_train_model():
    """Load the project CSV and fit the notebook's Naive Bayes workflow."""
    df = pd.read_csv(DATA_FILE)
    missing = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))

    df = df[REQUIRED_COLUMNS].copy()
    df = df.drop(columns=["Applicant_ID"])

    numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = df.select_dtypes(include=["object", "category"]).columns.tolist()

    if "Loan_Approved" not in df.columns:
        raise ValueError("CSV must include the Loan_Approved target column.")

    # Match the notebook: impute numeric and categorical columns before encoding.
    numeric_imputer = SimpleImputer(strategy="mean")
    df[numeric_columns] = numeric_imputer.fit_transform(df[numeric_columns])

    categorical_imputer = SimpleImputer(strategy="most_frequent")
    df[categorical_columns] = categorical_imputer.fit_transform(df[categorical_columns])

    education_encoder = LabelEncoder()
    df["Education_Level"] = education_encoder.fit_transform(df["Education_Level"].astype(str))

    target_encoder = LabelEncoder()
    df["Loan_Approved"] = target_encoder.fit_transform(df["Loan_Approved"].astype(str))
    target_names = [str(value) for value in target_encoder.classes_]

    one_hot_encoder = OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore",
    )
    encoded = one_hot_encoder.fit_transform(df[CATEGORICAL_COLUMNS].astype(str))
    encoded_names = one_hot_encoder.get_feature_names_out(CATEGORICAL_COLUMNS)
    encoded_df = pd.DataFrame(encoded, columns=encoded_names, index=df.index)

    df = pd.concat([df.drop(columns=CATEGORICAL_COLUMNS), encoded_df], axis=1)

    # Match the notebook's later feature experiment.
    df["DTI_Ratio_sq"] = df["DTI_Ratio"] ** 2
    df["Credit_Score_sq"] = df["Credit_Score"] ** 2
    X = df.drop(columns=["Loan_Approved", "Credit_Score", "DTI_Ratio"])
    y = df["Loan_Approved"]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=None
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = GaussianNB()
    model.fit(X_train_scaled, y_train)

    return {
        "model": model,
        "scaler": scaler,
        "feature_columns": X.columns.tolist(),
        "target_names": target_names,
        "education_encoder": education_encoder,
        "one_hot_encoder": one_hot_encoder,
    }


try:
    model_bundle = load_and_train_model()
except FileNotFoundError:
    st.error(
        f"Could not find `{DATA_FILE}`. Put the CSV beside `app.py` in your GitHub repository."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not prepare the model: {error}")
    st.stop()

st.markdown("### Applicant details")
st.write("Enter the application information below, then select **Predict eligibility**.")

with st.form("loan_application"):
    left, middle, right = st.columns(3)

    with left:
        applicant_income = st.number_input("Applicant monthly income", min_value=0.0, value=50000.0, step=1000.0)
        coapplicant_income = st.number_input("Co-applicant monthly income", min_value=0.0, value=0.0, step=1000.0)
        employment_status = st.selectbox("Employment status", ["Salaried", "Self-Employed", "Business"])
        age = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)
        marital_status = st.selectbox("Marital status", ["Single", "Married"])
        dependents = st.number_input("Number of dependents", min_value=0, max_value=20, value=0, step=1)
        gender = st.selectbox("Gender", ["Female", "Male"])

    with middle:
        credit_score = st.number_input("Credit score", min_value=0.0, value=650.0, step=1.0)
        existing_loans = st.number_input("Existing loans", min_value=0, max_value=50, value=0, step=1)
        dti_ratio = st.number_input("Debt-to-income ratio", min_value=0.0, value=0.3, step=0.01, format="%.2f")
        savings = st.number_input("Savings", min_value=0.0, value=100000.0, step=5000.0)
        collateral_value = st.number_input("Collateral value", min_value=0.0, value=0.0, step=5000.0)
        education_level = st.selectbox("Education level", ["Undergraduate", "Graduate", "Postgraduate"])
        employer_category = st.selectbox("Employer category", ["Private", "Govt", "Self"])

    with right:
        loan_amount = st.number_input("Requested loan amount", min_value=0.0, value=500000.0, step=10000.0)
        loan_term = st.number_input("Loan term (months)", min_value=1, max_value=600, value=60, step=1)
        loan_purpose = st.selectbox("Loan purpose", ["Personal", "Home", "Education", "Business"])
        property_area = st.selectbox("Property area", ["Urban", "Semi-Urban", "Rural"])

    submitted = st.form_submit_button("Predict eligibility", type="primary", use_container_width=True)

if submitted:
    raw_input = {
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

    sample = pd.DataFrame([raw_input])
    sample["Education_Level"] = model_bundle["education_encoder"].transform(
        sample["Education_Level"].astype(str)
    )

    encoded = model_bundle["one_hot_encoder"].transform(sample[CATEGORICAL_COLUMNS].astype(str))
    encoded_df = pd.DataFrame(
        encoded,
        columns=model_bundle["one_hot_encoder"].get_feature_names_out(CATEGORICAL_COLUMNS),
        index=sample.index,
    )
    sample = pd.concat([sample.drop(columns=CATEGORICAL_COLUMNS), encoded_df], axis=1)
    sample["DTI_Ratio_sq"] = sample["DTI_Ratio"] ** 2
    sample["Credit_Score_sq"] = sample["Credit_Score"] ** 2
    sample = sample.drop(columns=["Credit_Score", "DTI_Ratio"])
    sample = sample.reindex(columns=model_bundle["feature_columns"], fill_value=0)

    prediction = model_bundle["model"].predict(model_bundle["scaler"].transform(sample))[0]
    label = model_bundle["target_names"][int(prediction)]
    probability = model_bundle["model"].predict_proba(model_bundle["scaler"].transform(sample))[0].max()

    st.markdown("### Prediction")
    if label.strip().lower() in {"1", "yes", "approved", "true"}:
        st.success(f"Model prediction: **Approved** · confidence {probability:.1%}")
    else:
        st.warning(f"Model prediction: **Not approved** · confidence {probability:.1%}")
