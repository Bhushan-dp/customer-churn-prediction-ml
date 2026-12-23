# AI-Powered Customer Churn Prediction and Intelligent Decision Support Platform

## 1. Project Overview

I developed this project to predict customer churn using machine learning techniques and provide an interactive decision-support platform for identifying customers who may be at risk of leaving a service.

The application analyses customer behaviour, transaction activity, service interactions, satisfaction scores and payment-related information to estimate churn probability.

The main objective is to help businesses identify potentially at-risk customers and prioritise appropriate retention activities.

## 2. Dataset Information

The project uses a customer churn dataset containing approximately 2,200 records and 18 original columns.

For data privacy and responsible data-handling practices, the original dataset (Client Data Set for Student Project Workbook.xlsx) is not included in this public GitHub repository.

To execute the Google Colab notebook, upload your authorised project dataset separately when prompted.

The notebook includes dataset validation checks to verify the expected column names and data structure before proceeding with the machine learning workflow.

## 3. Project Objectives

- Analyse customer churn patterns using exploratory data analysis.
- Perform data preprocessing and feature engineering.
- Train and compare different machine learning classification algorithms.
- Predict customer churn probability.
- Classify customers into Low, Medium and High risk categories.
- Provide rule-based retention recommendation prompts.
- Develop an interactive application using Streamlit.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| Matplotlib | Data visualisation |
| Seaborn | Exploratory data analysis |
| Joblib | Model persistence |
| Streamlit | Interactive web application |

## 5. Machine Learning Workflow

1. Business problem identification
2. Dataset understanding and quality assessment
3. Exploratory Data Analysis (EDA)
4. Data preprocessing
5. Feature engineering
6. Model training and comparison
7. Hyperparameter and threshold evaluation
8. Model performance evaluation
9. Churn risk classification
10. Retention recommendation design
11. Streamlit application development

## 6. Machine Learning Models

The following classification algorithms were considered:

- Logistic Regression
- Random Forest Classifier
- Gradient Boosting Classifier

Logistic Regression was selected for the current application, considering its interpretability and suitability for the decision-support prototype.

## 7. Model Evaluation Results

The current application metadata reports the following results:

| Metric | Result |
|---|---:|
| Accuracy | 82.73% |
| Precision | 36.62% |
| Recall | 45.61% |
| F1-score | 40.63% |
| ROC-AUC | 0.7800 |
| PR-AUC | 0.4422 |

The evaluation highlights the importance of considering precision, recall and class imbalance rather than relying only on accuracy.

## 8. Customer Risk Classification

The application categorises predicted churn probability into three risk levels:

- **Low Risk:** Probability below 0.30
- **Medium Risk:** Probability from 0.30 to below 0.60
- **High Risk:** Probability of 0.60 or above

The binary churn prediction threshold and risk-band boundaries serve different purposes.

## 9. Application Features

- Upload customer data for prediction.
- Generate customer churn probabilities.
- Display customer risk categories.
- View prediction summaries.
- Identify potentially high-risk customers.
- Display rule-based retention recommendation prompts.

## 10. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/Bhushan-dp/customer-churn-prediction-ml.git
cd customer-churn-prediction-ml
```

### Create a virtual environment

```bash
python -m venv venv
```

### Activate the environment on Windows

```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the Streamlit application

```bash
streamlit run app.py
```

## 11. Project Limitations

This project is an academic machine learning prototype and has not been validated through a live business deployment.

The predictions are estimates, not confirmed future customer behaviour. Retention recommendations are rule-based prompts and have not been established as causally effective interventions.

The dataset does not contain the date information needed to establish a precise future churn prediction horizon. Further temporal validation and business testing would be required before production use.

## 12. Future Enhancements

- Integrate the application with a live customer database.
- Improve model performance through additional experimentation.
- Implement advanced explainability using SHAP.
- Add automated model monitoring and retraining.
- Conduct further fairness and robustness testing.
- Evaluate retention recommendations through controlled business experiments.

## 13. Author

**Bhushan D. Pudke**

Master of Computer Applications (MCA)  
Specialization: Artificial Intelligence and Machine Learning  


GitHub: https://github.com/Bhushan-dp
