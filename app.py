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

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="ML Classification Dashboard",
    page_icon="🧠",
    layout="wide"
)

# --------------------------------------------------
# Custom Styling
# --------------------------------------------------

st.markdown(
    """
    <style>

    /* Main background */
    .stApp {
        background-color: #f5f7fb;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #172554, #2563eb);
        padding: 28px;
        border-radius: 18px;
        margin-bottom: 25px;
        text-align: center;
        color: white;
        box-shadow: 0 6px 18px rgba(0,0,0,0.12);
    }

    .main-header h1 {
        margin: 0;
        font-size: 34px;
        font-weight: 700;
    }

    .main-header p {
        margin-top: 8px;
        font-size: 16px;
        opacity: 0.9;
    }

    /* Section title */
    .section-title {
        font-size: 23px;
        font-weight: 700;
        color: #172554;
        margin-top: 25px;
        margin-bottom: 12px;
    }

    /* Information box */
    .info-box {
        background: white;
        padding: 20px;
        border-radius: 14px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 3px 12px rgba(0,0,0,0.06);
        margin-bottom: 20px;
    }

    /* Metric cards */
    .metric-card {
        background: white;
        border-radius: 16px;
        padding: 20px 15px;
        text-align: center;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 14px rgba(0,0,0,0.07);
        min-height: 120px;
    }

    .metric-label {
        color: #64748b;
        font-size: 14px;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.7px;
    }

    .metric-value {
        color: #2563eb;
        font-size: 30px;
        font-weight: 750;
        margin-top: 10px;
    }

    /* Model badge */
    .model-badge {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        margin-bottom: 15px;
    }

    /* Confusion matrix */
    .matrix-container {
        background: white;
        padding: 25px;
        border-radius: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 14px rgba(0,0,0,0.07);
        text-align: center;
    }

    .matrix-title {
        font-size: 18px;
        font-weight: 700;
        color: #172554;
        margin-bottom: 20px;
    }

    .matrix-table {
        margin: auto;
        border-collapse: separate;
        border-spacing: 8px;
    }

    .matrix-table th {
        padding: 10px 18px;
        color: #475569;
        font-size: 14px;
    }

    .matrix-table td {
        width: 120px;
        height: 80px;
        border-radius: 12px;
        font-size: 25px;
        font-weight: 750;
        text-align: center;
        vertical-align: middle;
    }

    .tn {
        background-color: #dcfce7;
        color: #166534;
    }

    .fp {
        background-color: #fee2e2;
        color: #991b1b;
    }

    .fn {
        background-color: #ffedd5;
        color: #9a3412;
    }

    .tp {
        background-color: #dbeafe;
        color: #1e40af;
    }

    .matrix-label {
        font-size: 12px;
        font-weight: 600;
        display: block;
        margin-top: 4px;
        opacity: 0.75;
    }

    /* Uploaded data */
    .data-info {
        background: white;
        padding: 14px 20px;
        border-radius: 12px;
        border-left: 5px solid #2563eb;
        margin-bottom: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Header
# --------------------------------------------------

st.markdown(
    """
    <div class="main-header">
        <h1>🧠 Machine Learning Classification Dashboard</h1>
        <p>Breast Cancer Wisconsin (Diagnostic) Dataset</p>
    </div>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Load Models
# --------------------------------------------------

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

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("⚙️ Model Selection")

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

st.sidebar.info(
    "Select a model and upload the test dataset "
    "to evaluate its classification performance."
)

# --------------------------------------------------
# File Upload
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📂 Upload Test Data</div>',
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Upload test_data.csv",
    type=["csv"]
)

# --------------------------------------------------
# Processing
# --------------------------------------------------

if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    st.markdown(
        f"""
        <div class="data-info">
            <b>Dataset loaded successfully</b><br>
            Rows: {test_data.shape[0]} &nbsp;&nbsp;|
            Columns: {test_data.shape[1]}
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.expander("Preview Uploaded Test Data"):
        st.dataframe(
            test_data.head(),
            use_container_width=True
        )

    # --------------------------------------------------
    # Selected Model
    # --------------------------------------------------

    st.markdown(
        f"""
        <div class="model-badge">
            Selected Model: {model_name}
        </div>
        """,
        unsafe_allow_html=True
    )

    # --------------------------------------------------
    # Separate Features and Target
    # --------------------------------------------------

    X_uploaded = test_data.drop(
        columns=["Diagnosis"]
    )

    y_uploaded = test_data["Diagnosis"]

    # --------------------------------------------------
    # Scaling
    # --------------------------------------------------

    if model_name in [
        "Logistic Regression",
        "kNN",
        "Naive Bayes"
    ]:

        X_model = scaler.transform(
            X_uploaded
        )

    else:

        X_model = X_uploaded

    # --------------------------------------------------
    # Select Model
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Predictions
    # --------------------------------------------------

    y_pred = model.predict(
        X_model
    )

    y_prob = model.predict_proba(
        X_model
    )[:, 1]

    # --------------------------------------------------
    # Evaluation Metrics
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Metrics
    # --------------------------------------------------

    st.markdown(
        '<div class="section-title">📊 Model Performance</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Accuracy</div>
                <div class="metric-value">
                    {accuracy * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">AUC</div>
                <div class="metric-value">
                    {auc * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Precision</div>
                <div class="metric-value">
                    {precision * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    col4, col5, col6 = st.columns(3)

    with col4:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Recall</div>
                <div class="metric-value">
                    {recall * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col5:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">F1 Score</div>
                <div class="metric-value">
                    {f1 * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col6:

        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">MCC</div>
                <div class="metric-value">
                    {mcc:.4f}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    st.markdown(
        '<div class="section-title">🔍 Confusion Matrix</div>',
        unsafe_allow_html=True
    )

    cm = confusion_matrix(
        y_uploaded,
        y_pred
    )

    st.markdown(
        f"""
        <div class="matrix-container">

            <div class="matrix-title">
                {model_name} - Confusion Matrix
            </div>

            <table class="matrix-table">

                <tr>
                    <th></th>
                    <th>Predicted 0</th>
                    <th>Predicted 1</th>
                </tr>

                <tr>
                    <th>Actual 0</th>

                    <td class="tn">
                        {cm[0][0]}
                        <span class="matrix-label">
                            True Negative
                        </span>
                    </td>

                    <td class="fp">
                        {cm[0][1]}
                        <span class="matrix-label">
                            False Positive
                        </span>
                    </td>

                </tr>

                <tr>
                    <th>Actual 1</th>

                    <td class="fn">
                        {cm[1][0]}
                        <span class="matrix-label">
                            False Negative
                        </span>
                    </td>

                    <td class="tp">
                        {cm[1][1]}
                        <span class="matrix-label">
                            True Positive
                        </span>
                    </td>

                </tr>

            </table>

        </div>
        """,
        unsafe_allow_html=True
    )

   # --------------------------------------------------
# Confusion Matrix
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔍 Confusion Matrix</div>',
    unsafe_allow_html=True
)

cm = confusion_matrix(
    y_uploaded,
    y_pred
)

# Display the confusion matrix using a custom HTML grid
import streamlit.components.v1 as components

tn = cm[0][0]
fp = cm[0][1]
fn = cm[1][0]
tp = cm[1][1]

matrix_html = f"""
<!DOCTYPE html>
<html>
<head>
<style>

body {{
    margin: 0;
    font-family: Arial, sans-serif;
    background: transparent;
}}

.matrix-container {{
    background: white;
    padding: 25px;
    border-radius: 16px;
    border: 1px solid #e2e8f0;
    text-align: center;
}}

.matrix-title {{
    font-size: 20px;
    font-weight: 700;
    color: #172554;
    margin-bottom: 20px;
}}

.matrix {{
    display: grid;
    grid-template-columns: 110px 150px 150px;
    grid-template-rows: 55px 120px 120px;
    gap: 8px;
    justify-content: center;
    align-items: stretch;
}}

.header {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    font-weight: 700;
    color: #475569;
}}

.row-label {{
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 14px;
    font-weight: 700;
    color: #475569;
}}

.cell {{
    border-radius: 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
}}

.value {{
    font-size: 30px;
    font-weight: 750;
}}

.label {{
    font-size: 12px;
    margin-top: 6px;
    font-weight: 600;
}}

.tn {{
    background: #dcfce7;
    color: #166534;
}}

.fp {{
    background: #fee2e2;
    color: #991b1b;
}}

.fn {{
    background: #ffedd5;
    color: #9a3412;
}}

.tp {{
    background: #dbeafe;
    color: #1e40af;
}}

</style>
</head>

<body>

<div class="matrix-container">

    <div class="matrix-title">
        {model_name} - Confusion Matrix
    </div>

    <div class="matrix">

        <div></div>

        <div class="header">
            Predicted 0
        </div>

        <div class="header">
            Predicted 1
        </div>


        <div class="row-label">
            Actual 0
        </div>

        <div class="cell tn">
            <div class="value">{tn}</div>
            <div class="label">True Negative</div>
        </div>

        <div class="cell fp">
            <div class="value">{fp}</div>
            <div class="label">False Positive</div>
        </div>


        <div class="row-label">
            Actual 1
        </div>

        <div class="cell fn">
            <div class="value">{fn}</div>
            <div class="label">False Negative</div>
        </div>

        <div class="cell tp">
            <div class="value">{tp}</div>
            <div class="label">True Positive</div>
        </div>

    </div>

</div>

</body>
</html>
"""

components.html(
    matrix_html,
    height=380
)

# --------------------------------------------------
# Confusion Matrix Values
# --------------------------------------------------

with st.expander("View Confusion Matrix Values"):

    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=[
            "Predicted 0",
            "Predicted 1"
        ]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )
