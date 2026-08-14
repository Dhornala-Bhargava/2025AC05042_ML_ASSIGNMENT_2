import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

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

# -----------------------------
# Custom Page Styling
# -----------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 36px;
        font-weight: 700;
        text-align: center;
        margin-bottom: 5px;
    }

    .subtitle {
        text-align: center;
        font-size: 17px;
        margin-bottom: 30px;
    }

    .metric-card {
        padding: 18px;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 15px;
        border: 1px solid #dddddd;
    }

    .metric-title {
        font-size: 16px;
        font-weight: 600;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 28px;
        font-weight: 700;
    }

    .section-title {
        font-size: 24px;
        font-weight: 650;
        margin-top: 20px;
        margin-bottom: 15px;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Page Header
# -----------------------------

st.markdown(
    '<div class="main-title">Machine Learning Classification Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Compare multiple classification models using the '
    'Breast Cancer Wisconsin (Diagnostic) dataset.'
    '</div>',
    unsafe_allow_html=True
)

# -----------------------------
# Load Saved Models
# -----------------------------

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

# -----------------------------
# Model Selection
# -----------------------------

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

st.sidebar.markdown("---")

st.sidebar.write(
    "Select a model and upload the test dataset "
    "to view its performance."
)

# -----------------------------
# File Upload
# -----------------------------

st.markdown(
    '<div class="section-title">Upload Test Data</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)

if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    # -----------------------------
    # Uploaded Data
    # -----------------------------

    st.markdown(
        '<div class="section-title">Uploaded Test Data</div>',
        unsafe_allow_html=True
    )

    st.write(
        f"Rows: {test_data.shape[0]} | "
        f"Columns: {test_data.shape[1]}"
    )

    st.dataframe(
        test_data.head(),
        use_container_width=True
    )

    # -----------------------------
    # Separate Features and Target
    # -----------------------------

    X_uploaded = test_data.drop(
        columns=["Diagnosis"]
    )

    y_uploaded = test_data["Diagnosis"]

    # -----------------------------
    # Apply Scaling When Required
    # -----------------------------

    if model_name in [
        "Logistic Regression",
        "kNN",
        "Naive Bayes"
    ]:
        X_model = scaler.transform(X_uploaded)
    else:
        X_model = X_uploaded

    # -----------------------------
    # Select Model
    # -----------------------------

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

    # -----------------------------
    # Predictions
    # -----------------------------

    y_pred = model.predict(X_model)
    y_prob = model.predict_proba(X_model)[:, 1]

    # -----------------------------
    # Evaluation Metrics
    # -----------------------------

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

    # -----------------------------
    # Display Evaluation Metrics
    # -----------------------------

    st.markdown(
        '<div class="section-title">Evaluation Metrics</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Accuracy</div>
                <div class="metric-value">{accuracy * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">AUC</div>
                <div class="metric-value">{auc * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Precision</div>
                <div class="metric-value">{precision * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    col4, col5, col6 = st.columns(3)

    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Recall</div>
                <div class="metric-value">{recall * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col5:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">F1 Score</div>
                <div class="metric-value">{f1 * 100:.2f}%</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col6:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">MCC</div>
                <div class="metric-value">{mcc:.4f}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # -----------------------------
    # Confusion Matrix
    # -----------------------------

    st.markdown(
        '<div class="section-title">Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    cm = confusion_matrix(
        y_uploaded,
        y_pred
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    image = ax.imshow(cm, interpolation="nearest")

    ax.set_title(
        f"Confusion Matrix - {model_name}"
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["0", "1"])
    ax.set_yticklabels(["0", "1"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                fontsize=14
            )

    fig.colorbar(
        image,
        ax=ax
    )

    st.pyplot(
        fig,
        use_container_width=False
    )

    # -----------------------------
    # Confusion Matrix Values
    # -----------------------------

    st.write(
        "**Confusion Matrix Values:**"
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )
