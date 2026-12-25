# Loan_Eligibility_Assessment

A machine learning notebook that explores applicant data and compares classification models for predicting the `Loan_Approved` target.

## Project overview

This project uses a loan applicant dataset with personal, employment, income, credit, and loan attributes. The notebook prepares the data, explores selected patterns, and evaluates three classification algorithms on a held-out test split.

## What I implemented

- Removed the applicant ID field from the model data.
- Filled missing numerical values with the column mean and missing categorical values with the most frequent value.
- Explored approval balance, category counts, income distributions, selected feature distributions, and correlations with charts.
- Encoded `Education_Level` and the target with label encoding, and applied one-hot encoding to selected categorical features.
- Split the data into training and test sets (80/20, `random_state=42`) and standardized the features.
- Trained and evaluated Logistic Regression, K-Nearest Neighbors (`k=5`), and Gaussian Naive Bayes.
- Added squared `DTI_Ratio` and `Credit_Score` features in a later experiment and evaluated Gaussian Naive Bayes again.
- Reported precision, recall, F1 score, accuracy, and confusion matrices.

## Evaluation results

Results shown are the saved notebook outputs for its 20% test split.

| Model / experiment | Precision | Recall | F1 score | Accuracy |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.783 | 0.770 | 0.777 | 0.865 |
| K-Nearest Neighbors (`k=5`) | 0.627 | 0.525 | 0.571 | 0.760 |
| Gaussian Naive Bayes | 0.804 | 0.738 | 0.769 | 0.865 |
| Gaussian Naive Bayes with squared DTI and credit score features | 0.811 | 0.705 | 0.754 | 0.860 |

## Dataset

The notebook expects a CSV file named `loan_approval_data.csv` in the working directory. The notebook and problem statement describe fields including applicant income, co-applicant income, employment status, age, credit score, debt-to-income ratio, savings, loan amount, loan term, and `Loan_Approved`.

The dataset file is not included here. Add the authorized dataset locally before running the notebook, and avoid committing private or sensitive applicant data.

## Run the notebook

1. Install Python and Jupyter, then install the libraries used in the notebook:

   ```bash
   pip install numpy pandas seaborn matplotlib scikit-learn jupyter
   ```

2. Place `loan_approval_data.csv` beside the notebook.
3. Open `Loan_Eligibility_Assessment.ipynb` in Jupyter and run the cells from top to bottom.

## Tools

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Jupyter Notebook
