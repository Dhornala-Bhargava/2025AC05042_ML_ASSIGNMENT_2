# Machine Learning Assignment - 2

## a. Problem Statement

The objective of this assignment is to implement and compare multiple
machine learning classification models on a classification dataset.

The Breast Cancer Wisconsin (Diagnostic) dataset is used to classify
breast cancer cases into two classes:

- 0 = Benign
- 1 = Malignant

The implemented classification models are evaluated using six evaluation
metrics:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

The trained models are also integrated into an interactive Streamlit
application for evaluating the models using test data.

---

## b. Dataset Description

The dataset used for this assignment is the Breast Cancer Wisconsin
(Diagnostic) Dataset.

The dataset contains 569 instances and 30 numerical features. The target
variable is Diagnosis.

The original diagnosis labels were encoded as:

- B → 0 (Benign)
- M → 1 (Malignant)

The dataset was divided into:

- Training set: 455 instances (80%)
- Testing set: 114 instances (20%)

A stratified train-test split was used to preserve the class distribution.

StandardScaler was used for Logistic Regression, k-Nearest Neighbors
(kNN), and Gaussian Naive Bayes. Decision Tree and Random Forest were
trained using the original feature values.

---

## c. Github Repository Link

GitHub Repository:

https://github.com/Dhornala-Bhargava/2025AC05042_ML_ASSIGNMENT_2/tree/main


The repository contains:

- app.py
- requirements.txt
- README.md
- test_data.csv
- Saved model files
- Machine learning implementation notebook

---

## d. Models Used

The following classification models were implemented on the same dataset:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor Classifier (kNN)
4. Naive Bayes Classifier - Gaussian
5. Ensemble Model - Random Forest

For each model, the following evaluation metrics were calculated:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree | 0.9298 | 0.9246 | 0.9048 | 0.9048 | 0.9048 | 0.8492 |
| kNN | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes | 0.9211 | 0.9891 | 0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest (Ensemble) | 0.9737 | 0.9929 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |

### Observations on Model Performance

| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Logistic Regression performed very well. It achieved the highest AUC of 0.9960, indicating excellent discrimination between benign and malignant cases. It also achieved high Accuracy, Precision, Recall, F1 Score and MCC. |
| Decision Tree | Decision Tree achieved an Accuracy of 0.9298 and AUC of 0.9246. Its performance was lower than most of the other models across the evaluation metrics. |
| kNN | kNN achieved good performance with an Accuracy of 0.9561 and AUC of 0.9823. It achieved high Precision of 0.9744, while its Recall was 0.9048. |
| Naive Bayes | Naive Bayes achieved a high AUC of 0.9891. However, its Accuracy of 0.9211, Recall of 0.8571, F1 Score of 0.8889 and MCC of 0.8292 were lower compared with the other models. |
| Random Forest (Ensemble) | Random Forest achieved the highest Accuracy of 0.9737, Precision of 1.0000, F1 Score of 0.9630 and MCC of 0.9442. Its Recall was 0.9286, equal to Logistic Regression. It provided the strongest overall performance across the majority of the evaluation metrics. |
| Overall Winner for your dataset? | Random Forest (Ensemble). It achieved the highest Accuracy, Precision, F1 Score and MCC among the implemented models. Logistic Regression achieved the highest AUC, but Random Forest performed better on the majority of the evaluation metrics. |

---

## Live Streamlit Application

https://muxpcxgcfg9qjdqfaohblj.streamlit.app/

The Streamlit application provides:

- CSV test-data upload
- Model selection
- Model prediction
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- MCC
- Confusion Matrix
