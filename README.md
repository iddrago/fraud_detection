# 💳 Credit Card Fraud Detection System

An end-to-end machine learning project that detects fraudulent credit card transactions using advanced classification techniques, imbalance handling, threshold tuning, and interactive deployment with Streamlit.

---

# 🚀 Project Overview

Credit card fraud detection is a highly imbalanced classification problem where fraudulent transactions represent only a tiny fraction of total transactions.

This project focuses on:

* Handling severe class imbalance
* Building high-performance ML models
* Optimizing recall and ROC-AUC
* Threshold tuning for fraud sensitivity
* Interactive deployment using Streamlit

The final system allows users to:

* Test sample transactions
* Upload transaction CSV files
* Detect potentially fraudulent transactions
* Adjust fraud detection thresholds dynamically

---

# 📊 Dataset

The dataset used is the popular Kaggle Credit Card Fraud Detection dataset.

### Features

* `Time`
* `Amount`
* `V1` to `V28`

The `V1-V28` features are anonymized PCA-transformed variables to protect confidentiality.

### Target Variable

* `0` → Legitimate Transaction
* `1` → Fraudulent Transaction

---

# ⚠️ Problem Statement

Fraud detection datasets are extremely imbalanced.

Example:

* Legitimate transactions → ~99.8%
* Fraudulent transactions → ~0.2%

This makes traditional accuracy metrics misleading.

---

# 🧠 Machine Learning Workflow

## 1. Data Preprocessing

* Checked for null values
* Explored class imbalance
* Feature-target separation
* Train-test splitting

---

## 2. Baseline Models

Implemented:

* Logistic Regression
* Random Forest Classifier

Evaluated using:

* Precision
* Recall
* F1-Score
* ROC-AUC Score
* Confusion Matrix

---

## 3. Hyperparameter Tuning

Used `GridSearchCV` for optimization.

### Tuned Parameters

* `n_estimators`
* `max_depth`
* `min_samples_split`
* `learning_rate`
* `subsample`
* `colsample_bytree`

---

## 4. XGBoost Implementation

Implemented XGBoost for improved fraud detection performance.

Why XGBoost?

* Handles complex patterns efficiently
* Strong performance on tabular data
* Excellent ROC-AUC performance
* Robust against overfitting

---

## 5. Handling Imbalanced Data with SMOTE

Implemented:

### SMOTE (Synthetic Minority Oversampling Technique)

SMOTE generates synthetic minority-class samples to balance the dataset and improve fraud recall.

Benefits:

* Improved minority class learning
* Better fraud detection sensitivity
* Increased recall score

---

# 🎯 Threshold Tuning

Instead of relying only on the default threshold (`0.5`), custom thresholds were tested to optimize fraud detection performance.

### Tradeoff Learned

* Lower threshold → Higher recall, lower precision
* Higher threshold → Higher precision, lower recall

This demonstrated the real-world precision vs recall tradeoff in fraud detection systems.

---

# 📈 Model Evaluation

Evaluated using:

* Classification Report
* Confusion Matrix
* ROC Curve
* ROC-AUC Score

### Key Concepts Learned

* ROC Curve
* True Positive Rate (Recall)
* False Positive Rate
* Precision-Recall Tradeoff
* Threshold Optimization

---

# 🌐 Streamlit Deployment

Built an interactive fraud detection dashboard using Streamlit.

### Features

✅ Sample Transaction Testing
✅ Bulk CSV Fraud Detection
✅ Threshold Slider
✅ Fraud Probability Scores
✅ Flagged Fraud Transactions Section
✅ Modern UI with Custom CSS

---

# 🛠️ Tech Stack

### Languages & Libraries

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* XGBoost
* imbalanced-learn
* Streamlit

### Machine Learning

* Logistic Regression
* Random Forest
* XGBoost
* SMOTE
* GridSearchCV

---

# 📷 Screenshots

## ROC-AUC Curve

![alt text](Assets/ROC_AUC_curve.png)

## Streamlit Dashboard

![alt text](Assets/streamlit_dash.png)

## Confusion Matrix

![alt text](Assets/confusion_matrix_tr=0.5.png)

---

# 📌 Results

| Model               | Recall | ROC-AUC |
| ------------------- | ------ | ------- |
| Logistic Regression | 0.63      | 0.538       |
| Random Forest       | 0.82      | 0.954       |
| XGBoost             | 0.78      | 0.944       |
| XGBoost + SMOTE     | 0.63      | 0.983       |

---

# 📚 Key Learnings

Through this project, I learned:

* Handling imbalanced datasets
* SMOTE oversampling
* Hyperparameter tuning
* Threshold optimization
* ROC-AUC interpretation
* Precision vs Recall tradeoff
* Streamlit deployment
* Building production-style ML workflows

---

# ▶️ How to Run the Project

## Clone Repository

```bash
git clone <https://github.com/iddrago/fraud_detection.git>
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Run Streamlit App

```bash
streamlit run app.py
```

---

# 📬 Future Improvements

* Real-time fraud prediction API
* Explainable AI using SHAP
* Cloud deployment
* Live transaction monitoring
* Deep learning fraud models

---

# 👨‍💻 Author

Devansh Tekchandani

Second-Year Engineering Student | Machine Learning Enthusiast | AI & Data Science Learner
