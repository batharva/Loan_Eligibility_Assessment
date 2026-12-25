# Loan Eligibility Assessment

An end-to-end machine learning project that explores loan applicant data, compares classification models, and provides an interactive Streamlit demo for loan eligibility predictions.

🔗 **Live app:** [Loan Eligibility Assessment](https://loaneligibilityassessment.streamlit.app/)

## Project overview

The project uses applicant, employment, income, credit, and loan attributes to predict the `Loan_Approved` target. The Jupyter notebook contains the data exploration and model comparison work. The Streamlit app trains a Gaussian Naive Bayes model from the included CSV and lets users submit applicant details for a prediction.

## What I built

- Removed the applicant ID from the model features.
- Handled missing numerical values with mean imputation and missing categorical values with most-frequent imputation.
- Explored approval balance, category counts, income distributions, selected feature distributions, and correlations using visualizations.
- Encoded `Education_Level` and the target with label encoding, and one-hot encoded selected categorical features.
- Used an 80/20 train-test split with `random_state=42` and standardized features.
- Trained and evaluated Logistic Regression, K-Nearest Neighbors (`k=5`), and Gaussian Naive Bayes.
- Created squared `DTI_Ratio` and `Credit_Score` features for an additional Gaussian Naive Bayes experiment.
- Compared models using precision, recall, F1 score, accuracy, and confusion matrices.
- Built a Streamlit interface that accepts applicant information and displays the model prediction and class probabilities.

## Notebook evaluation results

These values are from the saved notebook outputs on its 20% test split.

| Model / experiment | Precision | Recall | F1 score | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.783 | 0.770 | 0.777 | 0.865 |
| K-Nearest Neighbors (`k=5`) | 0.627 | 0.525 | 0.571 | 0.760 |
| Gaussian Naive Bayes | 0.804 | 0.738 | 0.769 | 0.865 |
| Gaussian Naive Bayes with squared DTI and credit score features | 0.811 | 0.705 | 0.754 | 0.860 |

## Run locally

1. Clone this repository and open the project folder.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Make sure `loan_approval_data.csv` is beside `app.py` and the notebook.
4. Start the Streamlit app:

   ```bash
   streamlit run app.py
   ```

5. To explore the notebook, open `Loan_Eligibility_Assessment.ipynb` in Jupyter and run its cells.

## Dataset

The included `loan_approval_data.csv` contains the applicant data used by the notebook and Streamlit app. Its fields include applicant and co-applicant income, employment status, age, credit score, debt-to-income ratio, savings, loan amount, loan term, and the `Loan_Approved` target.

## Tools

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook · Streamlit
