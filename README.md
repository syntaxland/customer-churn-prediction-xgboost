## Customer Churn Prediction with Machine Learning 

This project builds a **Customer Churn Prediction model** using the Telco dataset from Kaggle. The goal is to predict whether a customer will **leave (churn)** based on demographics, subscription details, and billing information.

---

## What is Customer Churn?

Customer churn is the percentage of customers who stop using a company’s service during a given period.

**Why it matters:**

* Direct impact on recurring revenue
* Reduces Customer Lifetime Value (CLV)
* Signals product, pricing, or service issues
* Slows business growth

---

## Project Overview

This project walks through a complete, real-world ML workflow:

### 1️⃣ Exploratory Data Analysis (EDA)

* Analyze churn distribution (~27% churn rate)
* Visualize categorical features vs churn
* Compare numeric features (tenure, MonthlyCharges, TotalCharges)
* Correlation heatmap for numeric relationships

### 2️⃣ Data Cleaning

* Convert `TotalCharges` to numeric
* Handle missing values
* Remove duplicates
* Encode target (`Churn`: No → 0, Yes → 1)

### 3️⃣ Feature Engineering & Encoding

* Label Encoding for binary categorical variables
* One-Hot Encoding for multi-class features
* Standard scaling for numeric features
* Handle class imbalance using **SMOTE**

### 4️⃣ Model Building

Models implemented:

* Logistic Regression
* Random Forest Classifier
* XGBoost

Using:

* Scikit-learn Pipelines
* Stratified train-test split (80/20)
* Balanced training via SMOTE

### 5️⃣ Model Evaluation

Metrics used:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC

Also recommended:

* Confusion Matrix visualization
* ROC Curve comparison

---

## Sample Results

| Model               | Accuracy | Churn Recall |
| ------------------- | -------- | ------------ |
| Logistic Regression | ~75%     | ~74%         |
| Random Forest       | ~77%     | ~64%         |
| XGBoost             | ~77%     | ~66%         |

XGBoost and Random Forest achieved slightly higher overall accuracy, while Logistic Regression performed strongly in recall for churn customers.

---

## Installation

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```txt
pandas
numpy
matplotlib
seaborn
scikit-learn
imbalanced-learn
xgboost
kaggle
```

---

## Dataset

Telco Customer Churn dataset from Kaggle:

```bash
kaggle datasets download -d blastchar/telco-customer-churn
```

---

---

## Key Learnings

* Handling class imbalance properly is critical.
* Accuracy alone is misleading for churn problems.
* Recall for churn customers is often more important than overall accuracy.
* Business interpretation of metrics matters as much as model performance.

---

## Next Improvements

* Hyperparameter tuning (GridSearchCV / RandomizedSearchCV)
* Feature importance analysis
* Threshold tuning for business optimization
* Deploy model via Streamlit or FastAPI
* Cost-sensitive learning

---
