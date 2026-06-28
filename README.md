# Credit Card Fraud Detection using Machine Learning

This repository contains a comprehensive Machine Learning project designed to identify fraudulent credit card transactions. Utilizing the popular European cardholders dataset, the project compares several classification algorithms and addresses severe class imbalance using SMOTE.

---

## 📌 Project Overview

In credit card transaction datasets, fraud is extremely rare. In this dataset, out of **284,807 transactions**, only **492** are fraudulent. This represents a severe class imbalance of **~0.17%** (or a **1 : 577** ratio). 

To solve this problem, this project implements a complete machine learning pipeline:
1. **Exploratory Data Analysis (EDA)** to understand feature distribution.
2. **Data Balancing** using **SMOTE** (Synthetic Minority Over-sampling Technique) to balance the minority class in training.
3. **Feature Scaling** using `StandardScaler` to normalize the transaction amounts and time fields.
4. **Model Evaluation** comparing five different classification models on standard performance metrics: Accuracy, Precision, Recall, F1-Score, and ROC-AUC.

---

## 📊 Model Performance Comparison

The models were trained on the balanced SMOTE training set and tested on the original imbalanced test set (20% split). The final performance comparison is summarized below:

| Model | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 99.87% | 64.94% | 51.02% | 57.14% |
| **K-Nearest Neighbors (KNN)** | 99.84% | 53.00% | 84.00% | 65.00% |
| **Linear SVM** | 99.15% | 15.63% | 89.80% | 26.63% |
| **Decision Tree (max_depth=5)** | 98.07% | 7.40% | 88.78% | 13.66% |
| **Naive Bayes (Gaussian NB)** | 97.70% | 6.14% | 86.73% | 11.47% |

### Key Takeaways
- **Recall vs. Precision Trade-off**: In fraud detection, **Recall** is generally prioritized over Precision because missing a fraudulent transaction (False Negative) is much more costly than checking a false alarm (False Positive).
- **Linear SVM & Decision Tree** achieve the highest recall (~90%), meaning they detect ~90% of all fraudulent transactions, but they suffer from very low precision (~7.4% to 15.6%), generating many false positives.
- **K-Nearest Neighbors (KNN)** provides the best-balanced performance with a **Recall of 84.00%** and **Precision of 53.00%**, yielding the highest F1-score of **65.00%**.
- **Logistic Regression** achieves the highest precision (64.94%) and overall accuracy (99.87%), but only detects 51.02% of the frauds.

---

## 🛠️ Setup & Installation

### Prerequisites
Make sure you have Python 3.8+ installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/Thapan6/Credit-Card-Fraud-Detection-using-ML.git
cd Credit-Card-Fraud-Detection-using-ML
```

### 2. Install Dependencies
Install all required libraries using the provided `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 3. Download the Dataset
The dataset file `creditcard.csv` is too large to be hosted directly on GitHub. 
1. Download the dataset from [Kaggle - Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Unzip and place `creditcard.csv` in the root directory of this project.

### 4. Run the Project
Open Jupyter Notebook or your preferred IDE (e.g., VS Code) and run the notebook:
```bash
jupyter notebook "Fraudulent Transaction Detection.ipynb"
```

---

## 📂 Project Structure
```
├── Fraudulent Transaction Detection.ipynb  # Main Jupyter Notebook
├── README.md                              # Project documentation
├── requirements.txt                      # List of dependencies
└── .gitignore                            # Excluded files list
```
