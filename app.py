"""
Streamlit demo — Customer Churn Predictor

Run locally from the project root:
  streamlit run app.py

On Streamlit Community Cloud:
  Main file path: app.py
  Branch: your feature branch (or main, once merged)

Expects either:
  - models/churn_model.joblib  (from notebooks/07_final_pipeline.py)
  - or data/raw/Customer-Churn.csv  (fallback: trains a small model on first run)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "churn_model.joblib"

NUMERIC_FEATURES = ["tenure", "SeniorCitizen", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "Contract",
    "OnlineSecurity",
    "TechSupport",
    "Partner",
    "Dependents",
]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.40  # reasonable default if no saved threshold


# ---------------------------------------------------------------------------
# Model loading / fallback training
# ---------------------------------------------------------------------------
@st.cache_resource
def load_or_train_model():
    """Load saved artefacts, or train a lightweight fallback model."""
    if MODEL_PATH.exists():
        artefacts = joblib.load(MODEL_PATH)
        return (
            artefacts["pipeline"],
            float(artefacts.get("threshold", DEFAULT_THRESHOLD)),
            "saved",
        )

    if not DATA_PATH.exists():
        st.error(
            f"Neither `{MODEL_PATH}` nor `{DATA_PATH}` found. "
            "Run `python notebooks/07_final_pipeline.py` or add the CSV."
        )
        st.stop()

    df = pd.read_csv(DATA_PATH)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = df["Churn"].map({"Yes": 1, "No": 0})

    # Only use columns that exist
    cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    nums = [c for c in NUMERIC_FEATURES if c in df.columns]
    X = df[nums + cats]

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), nums),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cats,
            ),
        ]
    )
    pipe = Pipeline(
        [
            ("prep", preprocess),
            (
                "model",
                HistGradientBoostingClassifier(
                    max_depth=6,
                    learning_rate=0.08,
                    max_iter=200,
                    min_samples_leaf=20,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe, DEFAULT_THRESHOLD, "fallback"


def score_frame(pipe, threshold: float, data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with pred_proba and pred_label columns."""
    missing = [c for c in ALL_FEATURES if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    X = data[ALL_FEATURES].copy()
    X["SeniorCitizen"] = X["SeniorCitizen"].astype(int)
    X["tenure"] = X["tenure"].astype(int)
    X["MonthlyCharges"] = X["MonthlyCharges"].astype(float)
    X["TotalCharges"] = X["TotalCharges"].astype(float)

    proba = pipe.predict_proba(X)[:, 1]
    out = data.copy()
    out["pred_proba"] = proba
    out["pred_label"] = np.where(proba >= threshold, "Churn risk", "Low risk")
    return out


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Customer Churn Predictor", page_icon="📡", layout="centered")
st.title("Customer Churn Predictor")
st.caption("Score a single customer or upload a CSV. Uses the project’s trained pipeline.")

pipe, threshold, source = load_or_train_model()

if source == "saved":
    st.success(f"Loaded model from `models/churn_model.joblib` · threshold = **{threshold:.2f}**")
else:
    st.info(
        f"No saved model found — trained a fallback model from the CSV · "
        f"threshold = **{threshold:.2f}**. "
        "For the full tuned pipeline, run `notebooks/07_final_pipeline.py`."
    )

st.markdown(
    """
**Main risk drivers (from the analysis)**  
Month-to-month contract · short tenure · higher monthly charges · no online security / tech support
"""
)

tab_single, tab_batch, tab_about = st.tabs(["Single customer", "Batch CSV", "About"])

# ---- Single customer -------------------------------------------------------
with tab_single:
    st.subheader("Enter customer details")

    col1, col2 = st.columns(2)
    with col1:
        tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=1)
        monthly = st.number_input("Monthly charges", min_value=0.0, value=70.0, step=0.5)
        total = st.number_input(
            "Total charges",
            min_value=0.0,
            value=float(tenure * monthly),
            step=1.0,
            help="Often close to tenure × monthly charges for new customers.",
        )
        senior = st.selectbox("Senior citizen", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No")

    with col2:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        online_sec = st.selectbox(
            "Online security",
            ["No", "Yes", "No internet service"],
        )
        tech = st.selectbox(
            "Tech support",
            ["No", "Yes", "No internet service"],
        )
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    if st.button("Predict churn risk", type="primary"):
        row = pd.DataFrame(
            [
                {
                    "tenure": tenure,
                    "SeniorCitizen": senior,
                    "MonthlyCharges": monthly,
                    "TotalCharges": total,
                    "Contract": contract,
                    "OnlineSecurity": online_sec,
                    "TechSupport": tech,
                    "Partner": partner,
                    "Dependents": dependents,
                }
            ]
        )
        try:
            scored = score_frame(pipe, threshold, row)
            proba = float(scored["pred_proba"].iloc[0])
            label = scored["pred_label"].iloc[0]

            st.metric("Churn probability", f"{proba:.1%}")
            if label == "Churn risk":
                st.error(f"Flagged as **{label}** (threshold {threshold:.2f})")
            else:
                st.success(f"Flagged as **{label}** (threshold {threshold:.2f})")

            st.progress(min(max(proba, 0.0), 1.0))
        except Exception as e:
            st.exception(e)

# ---- Batch CSV -------------------------------------------------------------
with tab_batch:
    st.subheader("Upload a CSV to score")
    st.markdown(
        "The file must include at least these columns: "
        + ", ".join(f"`{c}`" for c in ALL_FEATURES)
    )

    uploaded = st.file_uploader("CSV file", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            scored = score_frame(pipe, threshold, batch)
            scored = scored.sort_values("pred_proba", ascending=False)

            st.write(f"Scored **{len(scored)}** rows · sorted by risk (highest first)")
            st.dataframe(
                scored[ALL_FEATURES + ["pred_proba", "pred_label"]],
                use_container_width=True,
            )

            csv_bytes = scored.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download scored CSV",
                data=csv_bytes,
                file_name="churn_scored.csv",
                mime="text/csv",
            )
        except Exception as e:
            st.exception(e)

# ---- About -----------------------------------------------------------------
with tab_about:
    st.markdown(
        f"""
### How this works
- Model: HistGradientBoosting classifier with scaled numeric features and one-hot categoricals.
- Decision rule: predict **Churn risk** if probability ≥ **{threshold:.2f}**.
- Lower threshold → catch more churners (higher recall), more false alarms.
- Higher threshold → fewer flags (higher precision), more missed churners.

### Project scripts
| Script | Role |
|--------|------|
| `01`–`03` | EDA, baseline, resampling |
| `04`–`05` | Features, models, interpretation |
| `06` | Hyperparameter tuning & threshold / cost analysis |
| `07` | Final pipeline → `models/churn_model.joblib` |

### Tip for Streamlit Community Cloud
Commit `data/raw/Customer-Churn.csv` **or** `models/churn_model.joblib`  
(or both). The app trains a fallback model if only the CSV is present.
"""
    )
