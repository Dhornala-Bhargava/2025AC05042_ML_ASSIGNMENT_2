
# Machine Learning Classification Assignment

## 1. Project Overview

This project implements and compares multiple machine learning classification models using the Breast Cancer Wisconsin (Diagnostic) dataset.

The objective is to classify breast cancer cases as:

- 0 = Benign
- 1 = Malignant

The following machine learning models were implemented and evaluated:

1. Logistic Regression
2. Decision Tree
3. k-Nearest Neighbors (kNN)
4. Gaussian Naive Bayes
5. Random Forest

The models were evaluated using:

- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- Matthews Correlation Coefficient (MCC)

---

## 2. Dataset

Dataset: Breast Cancer Wisconsin (Diagnostic) Dataset

The dataset contains 569 instances and 30 numerical features.

Target variable:

- 0 = Benign
- 1 = Malignant

The dataset was divided into:

- 80% training data
- 20% testing data

The test set contains 114 instances.

---

## 3. Preprocessing

The following preprocessing steps were performed:

1. The diagnosis labels were encoded:
   - B → 0
   - M → 1

2. The dataset was split into training and testing sets using an 80:20 ratio.

3. Stratified splitting was used to preserve the class distribution.

4. StandardScaler was used for models that benefit from feature scaling:
   - Logistic Regression
   - kNN
   - Gaussian Naive Bayes

Decision Tree and Random Forest were trained using the original feature values.

---

## 4. Machine Learning Models

### Logistic Regression

Logistic Regression is a linear classification algorithm that estimates the probability of a sample belonging to a particular class.

### Decision Tree

Decision Tree classifies samples by recursively splitting the feature space using decision rules.

### k-Nearest Neighbors

kNN classifies a sample based on the classes of its nearest neighboring training samples. Five neighbors were used in this implementation.

### Gaussian Naive Bayes

Gaussian Naive Bayes is a probabilistic classifier that assumes the continuous features follow Gaussian distributions within each class.

### Random Forest

Random Forest is an ensemble learning method that combines predictions from multiple decision trees.

---

## 5. Evaluation Results

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9649 | 0.9960 | 0.9750 | 0.9286 | 0.9512 | 0.9245 |
| Decision Tree | 0.9298 | 0.9246 | 0.9048 | 0.9048 | 0.9048 | 0.8492 |
| kNN | 0.9561 | 0.9823 | 0.9744 | 0.9048 | 0.9383 | 0.9058 |
| Naive Bayes | 0.9211 | 0.9891 | 0.9231 | 0.8571 | 0.8889 | 0.8292 |
| Random Forest | 0.9737 | 0.9929 | 1.0000 | 0.9286 | 0.9630 | 0.9442 |

---

## 6. Model Performance Observations

### Logistic Regression

Logistic Regression performed very well across all evaluation metrics. It achieved the highest AUC of 0.9960, indicating excellent discrimination between benign and malignant cases.

### Decision Tree

Decision Tree achieved reasonable classification performance but performed lower than the other models on most evaluation metrics. Its accuracy was 0.9298 and its AUC was 0.9246.

### kNN

kNN achieved good performance with an accuracy of 0.9561 and AUC of 0.9823. Its precision was high at 0.9744, although its recall was 0.9048.

### Naive Bayes

Naive Bayes achieved an AUC of 0.9891 but had lower accuracy, recall, F1 score and MCC compared with the other models. Its accuracy was 0.9211.

### Random Forest

Random Forest achieved the highest accuracy, precision, F1 score and MCC. It obtained an accuracy of 0.9737, precision of 1.0000, F1 score of 0.9630 and MCC of 0.9442.

---

## 7. Overall Best Model

Based on the evaluation results, **Random Forest** is the overall best-performing model for this experiment.

It achieved the highest:

- Accuracy: 0.9737
- Precision: 1.0000
- F1 Score: 0.9630
- MCC: 0.9442

Random Forest also achieved a recall of 0.9286, which is equal to the recall obtained by Logistic Regression.

Logistic Regression achieved the highest AUC of 0.9960, but Random Forest performed best on the majority of the evaluation metrics.

Therefore, Random Forest is selected as the overall best model for this dataset and test split.

---

## 8. Streamlit Application

The Streamlit application provides:

- CSV file upload
- Model selection dropdown
- Prediction using the selected model
- Accuracy
- AUC
- Precision
- Recall
- F1 Score
- MCC
- Confusion matrix

### Run the application

Install the required packages:

```bash
pip install -r requirements.txt
streamlit run app.py

## 9. Repository Structure

ML_Assignment_2/
│
├── app.py
├── requirements.txt
├── README.md
├── test_data.csv
│
└── model/
    ├── logistic_regression.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── naive_bayes.pkl
    ├── random_forest.pkl
    └── scaler.pkl
## 10. Conclusion

Five classification models were implemented and evaluated using six
performance metrics: Accuracy, AUC, Precision, Recall, F1 Score and MCC.

Random Forest achieved the strongest overall performance, with the
highest Accuracy, Precision, F1 Score and MCC.

Logistic Regression achieved the highest AUC.

Based on the majority of evaluation metrics, Random Forest was selected
as the overall best-performing model for this dataset and test split.
