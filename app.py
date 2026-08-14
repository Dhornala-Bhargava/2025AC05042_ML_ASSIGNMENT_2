
import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix
)

st.set_page_config(
    page_title="ML Classification Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("Machine Learning Classification Dashboard")

st.write(
    "Compare multiple classification models using the "
    "Breast Cancer Wisconsin (Diagnostic) dataset."
)

# Load saved models
logistic_model = joblib.load(
    "model/logistic_regression.pkl"
)

decision_tree_model = joblib.load(
    "model/decision_tree.pkl"
)

knn_model = joblib.load(
    "model/knn.pkl"
)

naive_bayes_model = joblib.load(
    "model/naive_bayes.pkl"
)

random_forest_model = joblib.load(
    "model/random_forest.pkl"
)

scaler = joblib.load(
    "model/scaler.pkl"
)

# Model selection
st.sidebar.header("Model Selection")

model_name = st.sidebar.selectbox(
    "Choose a classification model:",
    [
        "Logistic Regression",
        "Decision Tree",
        "kNN",
        "Naive Bayes",
        "Random Forest"
    ]
)

# File upload
st.header("Upload Test Data")

uploaded_file = st.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)

if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Test Data")

    st.write(
        f"Rows: {test_data.shape[0]} | "
        f"Columns: {test_data.shape[1]}"
    )

    st.dataframe(test_data.head())

    # Separate features and target
    X_uploaded = test_data.drop(
        columns=["Diagnosis"]
    )

    y_uploaded = test_data["Diagnosis"]

    # Apply scaling when required
    if model_name in [
        "Logistic Regression",
        "kNN",
        "Naive Bayes"
    ]:
        X_model = scaler.transform(X_uploaded)
    else:
        X_model = X_uploaded

    # Select model
    if model_name == "Logistic Regression":
        model = logistic_model

    elif model_name == "Decision Tree":
        model = decision_tree_model

    elif model_name == "kNN":
        model = knn_model

    elif model_name == "Naive Bayes":
        model = naive_bayes_model

    else:
        model = random_forest_model

    # Predictions
    y_pred = model.predict(X_model)
    y_prob = model.predict_proba(X_model)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(
        y_uploaded,
        y_pred
    )

    auc = roc_auc_score(
        y_uploaded,
        y_prob
    )

    precision = precision_score(
        y_uploaded,
        y_pred
    )

    recall = recall_score(
        y_uploaded,
        y_pred
    )

    f1 = f1_score(
        y_uploaded,
        y_pred
    )

    mcc = matthews_corrcoef(
        y_uploaded,
        y_pred
    )

    # Display metrics
    st.subheader("Evaluation Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", f"{accuracy:.4f}")
    col2.metric("AUC", f"{auc:.4f}")
    col3.metric("Precision", f"{precision:.4f}")

    col4, col5, col6 = st.columns(3)

    col4.metric("Recall", f"{recall:.4f}")
    col5.metric("F1 Score", f"{f1:.4f}")
    col6.metric("MCC", f"{mcc:.4f}")

    # Confusion matrix
    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_uploaded,
        y_pred
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    st.dataframe(cm_df)
