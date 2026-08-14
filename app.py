import streamlit as st
import pandas as pd
import joblib
import streamlit.components.v1 as components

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

    .stApp {
        background-color: #f5f7fb;
    }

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

    .section-title {
        font-size: 23px;
        font-weight: 700;
        color: #172554;
        margin-top: 25px;
        margin-bottom: 12px;
    }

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

    .model-badge {
        display: inline-block;
        background: #dbeafe;
        color: #1d4ed8;
        padding: 8px 18px;
        border-radius: 20px;
        font-weight: 700;
        margin-bottom: 15px;
    }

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
# Page Header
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
# Load Saved Models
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
# Sidebar - Model Selection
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
# Upload Test Data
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
# Process Uploaded Data
# --------------------------------------------------

if uploaded_file is not None:

    test_data = pd.read_csv(uploaded_file)

    # --------------------------------------------------
    # Dataset Information
    # --------------------------------------------------

    st.markdown(
        f"""
        <div class="data-info">
            <b>Dataset loaded successfully</b><br>
            Rows: {test_data.shape[0]}
            &nbsp;&nbsp; | &nbsp;&nbsp;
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
    # Apply Scaling When Required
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
    # Generate Predictions
    # --------------------------------------------------

    y_pred = model.predict(
        X_model
    )

    y_prob = model.predict_proba(
        X_model
    )[:, 1]

    # --------------------------------------------------
    # Calculate Evaluation Metrics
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
    # Display Model Performance
    # --------------------------------------------------

    st.markdown(
        '<div class="section-title">📊 Model Performance</div>',
        unsafe_allow_html=True
    )

    # First row of metrics

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    ACCURACY
                </div>
                <div style="
                    color:#2563eb;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
                    {accuracy * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col2:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    AUC
                </div>
                <div style="
                    color:#7c3aed;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
                    {auc * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col3:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    PRECISION
                </div>
                <div style="
                    color:#059669;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
                    {precision * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Second row of metrics

    col4, col5, col6 = st.columns(3)

    with col4:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    RECALL
                </div>
                <div style="
                    color:#ea580c;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
                    {recall * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col5:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    F1 SCORE
                </div>
                <div style="
                    color:#db2777;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
                    {f1 * 100:.2f}%
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with col6:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #dbeafe;
                border-radius:16px;
                padding:20px;
                text-align:center;
                box-shadow:0 4px 12px rgba(0,0,0,0.08);
            ">
                <div style="
                    color:#64748b;
                    font-size:14px;
                    font-weight:600;
                    letter-spacing:1px;
                ">
                    MCC
                </div>
                <div style="
                    color:#0891b2;
                    font-size:30px;
                    font-weight:700;
                    margin-top:10px;
                ">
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

    tn = cm[0][0]
    fp = cm[0][1]
    fn = cm[1][0]
    tp = cm[1][1]

    # --------------------------------------------------
    # Custom Confusion Matrix
    # --------------------------------------------------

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
                <div class="value">
                    {tn}
                </div>

                <div class="label">
                    True Negative
                </div>
            </div>

            <div class="cell fp">
                <div class="value">
                    {fp}
                </div>

                <div class="label">
                    False Positive
                </div>
            </div>

            <div class="row-label">
                Actual 1
            </div>

            <div class="cell fn">
                <div class="value">
                    {fn}
                </div>

                <div class="label">
                    False Negative
                </div>
            </div>

            <div class="cell tp">
                <div class="value">
                    {tp}
                </div>

                <div class="label">
                    True Positive
                </div>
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
    # Numerical Confusion Matrix
    # --------------------------------------------------

    with st.expander("View Confusion Matrix Values"):

        cm_df = pd.DataFrame(
            cm,
            index=[
                "Actual 0",
                "Actual 1"
            ],
            columns=[
                "Predicted 0",
                "Predicted 1"
            ]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )
