from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

# =========================================================
# 1. CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="FraudGuard | AI Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "fraud_model.pkl"

FRAUD_LABEL = 1       # 0 = Genuine, 1 = Fraud
THRESHOLD = 0.80      # Fixed threshold


# =========================================================
# 2. CUSTOM CSS
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

* {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #F5F8FF;
    color: #101F45;
}

.block-container {
    padding: 1.4rem 2rem 2rem 2rem;
    max-width: 1700px;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#EDF3FF,#F7FAFF);
    border-right: 1px solid #DCE7FF;
}

[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}

.brand {
    text-align: center;
    padding: 10px 0 28px;
}

.brand-icon {
    font-size: 62px;
    margin-bottom: 2px;
}

.brand-name {
    color: #10234F;
    font-size: 29px;
    font-weight: 800;
}

.brand-sub {
    color: #53678E;
    font-size: 13px;
}

.side-status {
    background: #E9F8F0;
    border: 1px solid #D0EFDE;
    padding: 14px;
    border-radius: 14px;
    color: #087B39;
    font-weight: 700;
    margin-top: 28px;
}

.hero {
    background: linear-gradient(110deg,#FFFFFF,#EAF2FF);
    border: 1px solid #E0E9FC;
    border-radius: 20px;
    padding: 25px 28px;
    margin-bottom: 18px;
    position: relative;
}

.hero h1 {
    color: #10234F;
    font-size: 29px;
    font-weight: 800;
    margin: 0 0 7px;
}

.hero p {
    color: #526486;
    font-size: 15px;
    margin: 0;
}

.engine {
    display: inline-block;
    background: #F0F5FF;
    border: 1px solid #D6E4FF;
    padding: 7px 13px;
    border-radius: 25px;
    color: #174A9D;
    font-size: 12px;
    font-weight: 700;
}

.upload-panel {
    background: #FFFFFF;
    border: 2px dashed #91B9FF;
    border-radius: 18px;
    text-align: center;
    padding: 20px 15px;
    margin: 8px 0 15px;
}

.upload-panel h3 {
    color: #10234F;
    margin: 5px 0;
}

.upload-panel p {
    color: #596B8E;
    margin: 0;
    font-size: 14px;
}

.metric {
    background: white;
    border: 1px solid #E0E9FA;
    border-radius: 17px;
    padding: 17px;
    min-height: 125px;
}

.metric.red {
    background: #FFF8F9;
    border-color: #F9E1E5;
}

.metric.green {
    background: #F5FCF7;
    border-color: #D8F0E0;
}

.metric.blue {
    background: #F8FAFF;
    border-color: #DCE7FF;
}

.metric-title {
    color: #354666;
    font-size: 13px;
    font-weight: 700;
}

.metric-number {
    color: #10234F;
    font-size: 31px;
    font-weight: 800;
    margin-top: 6px;
}

.metric.red .metric-number {
    color: #C3203D;
}

.metric.green .metric-number {
    color: #078C42;
}

.metric-note {
    font-size: 12px;
    color: #667796;
}

.panel {
    background: white;
    border: 1px solid #DFE8F8;
    border-radius: 17px;
    padding: 17px;
}

.panel-title {
    color: #142750;
    font-weight: 800;
    font-size: 16px;
    margin-bottom: 12px;
}

.step {
    text-align: center;
    color: #435779;
    font-size: 14px;
    font-weight: 700;
    padding: 8px;
}

.step-number {
    display: inline-block;
    background: #DCE6F8;
    color: #40577F;
    border-radius: 50%;
    padding: 7px 12px;
    margin-right: 7px;
}

.step.active .step-number {
    background: #1768EF;
    color: white;
}

.download-panel {
    background: linear-gradient(100deg,#E8F0FF,#F2F7FF);
    border: 1px solid #D8E5FF;
    border-radius: 16px;
    padding: 15px 18px;
    margin-top: 15px;
}

div.stButton > button {
    background: #1768EF;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #0755D4;
    color: white;
}

div.stDownloadButton > button {
    background: #1768EF;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 43px;
    font-weight: 700;
}

div.stDownloadButton > button:hover {
    background: #0755D4;
    color: white;
}

div[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #A9C7F7;
    border-radius: 13px;
    padding: 10px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #E1E9F7;
    border-radius: 12px;
}

hr {
    border-color: #D8E4FA;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD EXISTING MODEL
# =========================================================

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)


model = None
model_error = None

try:
    if MODEL_PATH.exists():
        model = load_model(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime
        )
    else:
        model_error = "fraud_model.pkl was not found."

except Exception as e:
    model_error = str(e)


# =========================================================
# 4. SESSION STATE
# =========================================================

if "results" not in st.session_state:
    st.session_state.results = None

if "source_name" not in st.session_state:
    st.session_state.source_name = None


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def hero(title, subtitle):
    st.markdown(f"""
    <div class="hero">
        <div style="display:flex;justify-content:space-between;
                    align-items:center;gap:15px;flex-wrap:wrap;">
            <div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            <div class="engine">🚀 Powered by XGBoost</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def metric_card(title, number, note, color):
    st.markdown(f"""
    <div class="metric {color}">
        <div class="metric-title">{title}</div>
        <div class="metric-number">{number}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def progress_steps(active):
    names = ["Upload file", "Analyze", "Review results"]

    cols = st.columns(3)

    for i, name in enumerate(names):
        with cols[i]:
            state = "active" if i <= active else ""

            st.markdown(f"""
            <div class="step {state}">
                <span class="step-number">{i+1}</span>
                {name}
            </div>
            """, unsafe_allow_html=True)


def predict_data(data):

    if model is None:
        raise ValueError("The trained model could not be loaded.")

    X = data.drop(columns=["Class"], errors="ignore").copy()

    expected = getattr(model, "feature_names_in_", None)

    if expected is not None:
        expected = list(expected)

        missing = [c for c in expected if c not in X.columns]

        if missing:
            raise ValueError(
                "Missing required model columns: "
                + ", ".join(missing[:12])
            )

        X = X[expected]

    else:
        expected_count = getattr(model, "n_features_in_", None)

        if expected_count is not None and X.shape[1] != expected_count:
            raise ValueError(
                f"Model expects {expected_count} features, "
                f"but received {X.shape[1]}."
            )

        st.warning(
            "Model feature names are unavailable. "
            "Column order must exactly match the training data."
        )

    X = X.apply(pd.to_numeric, errors="coerce")

    if X.isna().any().any():
        raise ValueError(
            "Dataset contains missing or non-numeric values. "
            "Please clean the dataset first."
        )

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite values.")

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The model does not support predict_proba."
        )

    classes = list(model.classes_)

    if FRAUD_LABEL not in classes:
        raise ValueError(
            f"Fraud label {FRAUD_LABEL} not found in model classes: {classes}. "
            "Expected class labels: 0 = Genuine and 1 = Fraud."
        )

    if len(classes) != 2:
        raise ValueError("A binary classification model is required.")

    fraud_index = classes.index(FRAUD_LABEL)

    probability = model.predict_proba(X)[:, fraud_index]

    output = data.copy()

    output.insert(
        0,
        "Transaction ID",
        [f"TXN-{1001+i}" for i in range(len(output))]
    )

    output["Fraud Probability"] = np.round(probability * 100, 2)

    output["Status"] = np.where(
        probability >= THRESHOLD,
        "Fraud",
        "Genuine"
    )

    return output


def make_chart(fraud, genuine):

    fig = go.Figure(data=[go.Pie(
        labels=["Genuine", "Fraud"],
        values=[genuine, fraud],
        hole=0.70,
        marker=dict(
            colors=["#39B86A", "#EF4056"],
            line=dict(color="white", width=3)
        ),
        textinfo="none"
    )])

    total = fraud + genuine
    percentage = (genuine / total * 100) if total else 0

    fig.add_annotation(
        text=f"<b>{percentage:.1f}%</b><br><sup>Genuine</sup>",
        showarrow=False,
        font=dict(size=18, color="#10234F")
    )

    fig.update_layout(
        height=235,
        margin=dict(t=5, b=5, l=5, r=5),
        showlegend=True,
        legend=dict(
            orientation="v",
            x=0.72,
            y=0.5,
            font=dict(size=12)
        ),
        paper_bgcolor="rgba(0,0,0,0)"
    )

    return fig


# =========================================================
# 6. SIDEBAR
# =========================================================

with st.sidebar:

    st.markdown("""
    <div class="brand">
        <div class="brand-icon">🛡️</div>
        <div class="brand-name">FraudGuard</div>
        <div class="brand-sub">AI-Powered Fraud Detection</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Analyze Transactions",
            "Results",
            "Help"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    if model is not None:
        st.markdown("""
        <div class="side-status">
            🟢 XGBoost Engine<br>
            &nbsp;&nbsp;&nbsp;&nbsp;Ready ⚡
        </div>
        """, unsafe_allow_html=True)
    else:
        st.error("Model not available")
        st.caption(model_error)

    st.markdown(
        "<br><p style='font-size:11px;color:#7D8DAA'>FraudGuard AI System</p>",
        unsafe_allow_html=True
    )


# =========================================================
# 7. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    hero(
        "Welcome to FraudGuard",
        "Check transactions for suspicious activity in a few simple steps."
    )

    uploaded = st.file_uploader(
        "Choose CSV file",
        type=["csv"],
        key="overview_upload",
        label_visibility="collapsed"
    )

    if uploaded is not None:
        st.session_state["pending_upload"] = uploaded

        st.success(f"File selected: {uploaded.name}")

        if st.button(
            "Continue to Analyze Transactions",
            use_container_width=True
        ):
            st.session_state["go_analyze"] = True
            st.rerun()

    progress_steps(0)

    results = st.session_state.results

    if results is None:
        total = 0
        fraud = 0
        genuine = 0
    else:
        total = len(results)
        fraud = int((results["Status"] == "Fraud").sum())
        genuine = int((results["Status"] == "Genuine").sum())

    st.markdown("<br>", unsafe_allow_html=True)

    a, b, c = st.columns(3)

    with a:
        metric_card(
            "🗄️ Total Transactions",
            f"{total:,}",
            "Analyzed transactions",
            "blue"
        )

    with b:
        metric_card(
            "⚠️ Potential Fraud",
            f"{fraud:,}",
            "Flagged for review",
            "red"
        )

    with c:
        metric_card(
            "🛡️ Genuine Transactions",
            f"{genuine:,}",
            "Marked as genuine",
            "green"
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if results is not None:

        left, right = st.columns([0.85, 1.8])

        with left:
            st.markdown(
                '<div class="panel"><div class="panel-title">◔ Transaction Distribution</div>',
                unsafe_allow_html=True
            )

            st.plotly_chart(
                make_chart(fraud, genuine),
                use_container_width=True,
                config={"displayModeBar": False}
            )

            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown(
                '<div class="panel"><div class="panel-title">▦ Results Preview</div>',
                unsafe_allow_html=True
            )

            st.dataframe(
                results[
                    [
                        "Transaction ID",
                        "Status",
                        "Fraud Probability"
                    ]
                ].head(5),
                use_container_width=True,
                hide_index=True
            )

            st.markdown("</div>", unsafe_allow_html=True)

    else:
        st.info(
            "Upload a transaction CSV file and analyze it to see "
            "your dashboard statistics here."
        )


# =========================================================
# 8. ANALYZE TRANSACTIONS PAGE
# =========================================================

elif page == "Analyze Transactions":

    hero(
        "Analyze Transactions",
        "Upload transaction data and scan it using your trained XGBoost model."
    )

    progress_steps(1)

    st.markdown("### Prediction Settings")

    left, right = st.columns(2)

    with left:
        st.metric("Fraud Class", "1 · Fraud")

    with right:
        st.metric("Fraud Threshold", f"{THRESHOLD:.0%}")

    st.caption("Class mapping: 0 = Genuine · 1 = Fraud")

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("### Upload Transaction Dataset")

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        key="analyze_upload"
    )

    if uploaded is not None:

        st.success(f"Selected file: {uploaded.name}")

        try:
            preview_data = pd.read_csv(uploaded, nrows=5)

            st.caption("Dataset preview")

            st.dataframe(
                preview_data,
                use_container_width=True,
                hide_index=True
            )

            uploaded.seek(0)

            if st.button(
                "🔍 Analyze Transactions",
                use_container_width=True
            ):

                if model is None:
                    st.error("Model unavailable: " + str(model_error))

                else:
                    with st.spinner(
                        "XGBoost is analyzing your transactions..."
                    ):
                        try:
                            uploaded.seek(0)

                            data = pd.read_csv(uploaded)

                            if data.empty:
                                raise ValueError(
                                    "The uploaded CSV is empty."
                                )

                            result = predict_data(data)

                            st.session_state.results = result
                            st.session_state.source_name = uploaded.name

                            st.success(
                                f"Analysis complete! "
                                f"{len(result):,} transactions analyzed."
                            )

                            st.rerun()

                        except Exception as e:
                            st.error(f"Analysis failed: {e}")

        except Exception as e:
            st.error(f"Could not read CSV: {e}")

    else:
        st.info(
            "Upload a CSV file containing the features used during model training."
        )


# =========================================================
# 9. RESULTS PAGE
# =========================================================

elif page == "Results":

    hero(
        "Analysis Results",
        "Review predictions, inspect fraud probabilities and export your results."
    )

    results = st.session_state.results

    if results is None:

        st.info(
            "No results available yet. Go to Analyze Transactions "
            "and upload a dataset first."
        )

    else:

        progress_steps(2)

        total = len(results)
        fraud = int((results["Status"] == "Fraud").sum())
        genuine = total - fraud

        a, b, c = st.columns(3)

        with a:
            metric_card(
                "Total Transactions",
                f"{total:,}",
                "Analyzed",
                "blue"
            )

        with b:
            metric_card(
                "Potential Fraud",
                f"{fraud:,}",
                "Flagged for review",
                "red"
            )

        with c:
            metric_card(
                "Genuine Transactions",
                f"{genuine:,}",
                "Marked as genuine",
                "green"
            )

        st.markdown("<br>", unsafe_allow_html=True)

        left, right = st.columns([0.85, 1.8])

        with left:
            st.markdown(
                '<div class="panel"><div class="panel-title">Transaction Distribution</div>',
                unsafe_allow_html=True
            )

            st.plotly_chart(
                make_chart(fraud, genuine),
                use_container_width=True,
                config={"displayModeBar": False}
            )

            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            st.markdown("### Results Preview")

            filter_choice = st.selectbox(
                "Filter transactions",
                [
                    "All Transactions",
                    "Fraud Only",
                    "Genuine Only"
                ]
            )

            if filter_choice == "Fraud Only":
                filtered = results[results["Status"] == "Fraud"]

            elif filter_choice == "Genuine Only":
                filtered = results[results["Status"] == "Genuine"]

            else:
                filtered = results

            st.dataframe(
                filtered.head(100),
                use_container_width=True,
                hide_index=True
            )

            if len(filtered) > 100:
                st.caption(
                    "Showing first 100 rows. Download the CSV for the complete result sheet."
                )

        st.markdown("<br>", unsafe_allow_html=True)

        st.markdown(
            '<div class="download-panel"><b>⬇ Complete Result Sheet</b><br>'
            '<span style="font-size:12px;color:#53678E">'
            'Includes original transaction data, predictions and fraud probabilities.'
            '</span></div>',
            unsafe_allow_html=True
        )

        csv_data = results.to_csv(index=False).encode("utf-8-sig")

        st.download_button(
            "⬇ Download Complete Result Sheet",
            data=csv_data,
            file_name="FraudGuard_Analysis_Results.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.caption(
            "The downloaded file includes every analyzed transaction, "
            "not just the preview rows."
        )


# =========================================================
# 10. HELP PAGE
# =========================================================

elif page == "Help":

    hero(
        "Help & User Guide",
        "Learn how to use FraudGuard to analyze transaction data."
    )

    st.markdown("### How to use FraudGuard")

    with st.expander("1. Upload your transaction dataset", expanded=True):
        st.write(
            "Open Analyze Transactions and upload a CSV file. "
            "The dataset must contain the features expected by the trained model."
        )

    with st.expander("2. Understand prediction settings"):
        st.write(
            "FraudGuard uses a fixed 80% fraud-probability threshold. "
            "A score of 80% or higher is classified as Fraud (class 1); "
            "a score below 80% is classified as Genuine (class 0). "
            "The threshold is set by the application and is not changed by the user."
        )

    with st.expander("3. Analyze transactions"):
        st.write(
            "Click Analyze Transactions. The saved XGBoost model will "
            "calculate fraud probabilities for the uploaded records."
        )

    with st.expander("4. Review and download results"):
        st.write(
            "Visit Results to inspect fraud predictions, filter records "
            "and download the complete CSV result sheet."
        )

    st.markdown("---")

    st.markdown("### Dataset compatibility")

    st.warning(
        "The application is designed for datasets containing the same "
        "features and preprocessing format used during model training. "
        "A completely different dataset cannot be reliably analyzed "
        "without retraining or adapting the model."
    )

    st.markdown("### Prediction configuration")
    st.write(f"Fraud threshold: **{THRESHOLD:.0%}**")
    st.write("Class 0: **Genuine**")
    st.write("Class 1: **Fraud**")

    st.markdown("### Model information")

    if model is not None:
        st.success("Trained model loaded successfully.")
        st.write("Model type:", model.__class__.__name__)
        st.write(
            "Expected features:",
            getattr(model, "n_features_in_", "Not available")
        )

    else:
        st.error(model_error)


# =========================================================
# 11. FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    FraudGuard AI · Machine Learning Based Fraud Detection System
</div>
""", unsafe_allow_html=True)