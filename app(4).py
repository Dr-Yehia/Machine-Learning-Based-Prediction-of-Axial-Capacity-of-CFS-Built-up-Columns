"""
Streamlit deployment app for:
Machine Learning-Based Prediction of Axial Capacity of CFS Built-up Columns

This app loads the final engineering-augmented CatBoost model and predicts the
experimental axial capacity Ptest(kN) for cold-formed steel built-up columns.

Expected repository structure:
.
├── app.py
├── requirements.txt
├── model/
│   ├── FINAL_SCIENTIFIC_MODEL_FULL_ENGINEERING.cbm
│   ├── deployment_schema.json
│   ├── deployment_engineering_features.csv
│   └── gui_input_template_engineering.csv
└── assets/
    ├── figures/      # optional result figures
    └── equations/    # optional symbolic equation text files
"""

from __future__ import annotations

import io
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# =============================================================================
# Page configuration
# =============================================================================
st.set_page_config(
    page_title="CFS Built-up Column Capacity Predictor",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =============================================================================
# Repository paths
# =============================================================================
ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
ASSETS_DIR = ROOT / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
EQUATIONS_DIR = ASSETS_DIR / "equations"

MODEL_FILE = MODEL_DIR / "FINAL_SCIENTIFIC_MODEL_FULL_ENGINEERING.cbm"
SCHEMA_FILE = MODEL_DIR / "deployment_schema.json"
FEATURES_FILE = MODEL_DIR / "deployment_engineering_features.csv"
TEMPLATE_FILE = MODEL_DIR / "gui_input_template_engineering.csv"
README_FILE = MODEL_DIR / "FINAL_SCIENTIFIC_MODEL_README.txt"


# =============================================================================
# Scientific constants and embedded benchmark values
# =============================================================================
TARGET_COLUMN = "Ptest(kN)"

FIXED_TEST_METRICS = pd.DataFrame(
    [
        ["CatBoost_Final_Model", 0.997, 6.28, 4.28, 3.24, 95.67, 100.00, 1.00, 208],
        ["Proposed_Symbolic", 0.938, 29.10, 20.83, 17.15, 39.42, 70.19, 1.03, 208],
        ["DSM_PDSM_s(kN)", 0.898, 37.18, 26.18, 21.14, 30.77, 67.31, 1.10, 208],
        ["ECP_2008_approx", 0.604, 73.34, 50.73, 38.53, 14.42, 29.81, 1.59, 208],
        ["EC3_alpha_0p34_weak", -0.462, 140.95, 86.33, 63.15, 16.83, 29.33, 0.88, 208],
        ["EC3_alpha_0p21_strong", -0.533, 144.35, 90.18, 66.75, 14.42, 28.85, 0.82, 208],
        ["AISC_LRFD", -1.023, 165.82, 105.34, 76.36, 14.42, 25.00, 0.76, 208],
        ["ECP_2012", -1.039, 166.45, 105.87, 76.96, 12.50, 22.12, 0.86, 208],
        ["SSRC_curve", -1.284, 176.17, 116.44, 84.85, 8.65, 21.15, 0.70, 208],
    ],
    columns=["Model", "R²", "RMSE (kN)", "MAE (kN)", "MAPE (%)", "Within ±10%", "Within ±20%", "Mean Ptest/Ppred", "n"],
)

FULL_DATASET_METRICS = pd.DataFrame(
    [
        ["CatBoost_Final_Model", 0.996, 7.48, 4.74, 3.42, 95.08, 99.71, 1.00, 1037],
        ["Proposed_Symbolic", 0.944, 28.97, 20.31, 16.22, 44.46, 72.42, 1.03, 1037],
        ["DSM_PDSM_s(kN)", 0.901, 38.64, 26.75, 23.17, 33.75, 67.31, 1.10, 1037],
        ["ECP_2008_approx", 0.639, 73.76, 49.21, 40.29, 15.72, 31.92, 1.51, 1037],
        ["EC3_alpha_0p34_weak", -0.494, 150.01, 90.52, 67.98, 14.37, 27.68, 0.84, 1037],
        ["EC3_alpha_0p21_strong", -0.579, 154.24, 95.25, 73.05, 13.21, 25.94, 0.79, 1037],
        ["ECP_2012", -1.095, 177.63, 111.46, 82.63, 10.13, 20.06, 0.83, 1037],
        ["AISC_LRFD", -1.095, 177.65, 112.37, 84.44, 11.09, 20.54, 0.73, 1037],
        ["SSRC_curve", -1.368, 188.87, 123.98, 94.09, 8.39, 16.78, 0.68, 1037],
    ],
    columns=["Model", "R²", "RMSE (kN)", "MAE (kN)", "MAPE (%)", "Within ±10%", "Within ±20%", "Mean Ptest/Ppred", "n"],
)

DEFAULT_NUMERIC_VALUES: Dict[str, float] = {
    "L(mm)": 359.0,
    "t(mm)": 1.18,
    "h(mm)": 122.0,
    "b(mm)": 55.0,
    "h_b (mm)": 122.0,
    "b_b(mm)": 110.0,
    "Area(mm)2": 623.7,
    "FS (mm)": 45.0,
    "Py(kN)": 182.71,
    "Fy(Mpa)": 292.945326,
    "E(Mpa)": 193900.0,
    "KL/rb": 6.86,
    "a/ri": 2.27,
    "(KL/rb)m": 7.24,
    "fcre (Mpa)": 36166.089664,
    "Pcre (kN)": 22556.790123,
    "λc_b": 0.09,
    "fne_b": 291.935225,
    "Pne_b": 182.08,
    "f(crl,crd)_s (Mpa)": 98.027898,
    "P(crl,crd)_s": 61.14,
    "λ(crl,crd)_s": 1.725712,
    "PDSM_s(kN)": 106.268041,
    "Lcrl_s": 90.0,
    "f(crl,crd)_ms (Mpa)": 98.027898,
    "P(crl,crd)_ms": 61.14,
    "λ(crl,crd)_ms": 1.725712,
    "PDSM_ms(kN)": 106.268041,
    "P(crl,crd)_b": 61.15,
    "Lcrl_b": 90.0,
    "λ(crl,crd)_b": 1.72,
    "PDSM_b (kN)": 106.27,
}

CATEGORY_OPTIONS: Dict[str, List[str]] = {
    "Section_Types": [
        "O-2C", "O-2U", "C-2U", "C-U+C", "C-2C-1", "C-2C-2", "C-2C-3", "C-2C-4",
        "O-3C-1", "O-3C-2", "O-3C-3", "O-4C", "HC-2C+U", "HC-4C", "HC-4U", "Unknown",
    ],
    "Sections_Category": ["Open", "Half-Closed", "Closed", "Unknown"],
    "BC": ["Fixed", "Pinned", "Semi-Fixed", "Unknown"],
    "Failure Mode_S": ["L", "D", "F", "FT", "L+F", "L+D", "D+L", "L+FT", "(L+F)-D", "Unknown"],
    "CFM": ["LG", "D", "G", "Unknown"],
    "Failure Mode_b": ["L", "D", "F", "FT", "L+F", "L-F", "L+D", "L+FT", "Unknown"],
}

FEATURE_GROUPS = {
    "Geometry and dimensions": ["L(mm)", "t(mm)", "h(mm)", "b(mm)", "h_b (mm)", "b_b(mm)", "Area(mm)2", "FS (mm)"],
    "Material and yield capacity": ["Py(kN)", "Fy(Mpa)", "E(Mpa)"],
    "Global slenderness and Euler-related features": ["KL/rb", "a/ri", "(KL/rb)m", "fcre (Mpa)", "Pcre (kN)", "λc_b", "fne_b", "Pne_b"],
    "Single-section DSM-related features": ["f(crl,crd)_s (Mpa)", "P(crl,crd)_s", "λ(crl,crd)_s", "PDSM_s(kN)", "Lcrl_s"],
    "Minimum single-section DSM-related features": ["f(crl,crd)_ms (Mpa)", "P(crl,crd)_ms", "λ(crl,crd)_ms", "PDSM_ms(kN)"],
    "Built-up DSM-related features": ["P(crl,crd)_b", "Lcrl_b", "λ(crl,crd)_b", "PDSM_b (kN)"],
    "Categorical engineering descriptors": ["Section_Types", "Sections_Category", "BC", "Failure Mode_S", "CFM", "Failure Mode_b"],
}


# =============================================================================
# UI Styling
# =============================================================================
def apply_style() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
        .hero-box {
            background: linear-gradient(135deg, #0B1F3A 0%, #0E3A66 45%, #155E96 100%);
            color: white;
            border-radius: 20px;
            padding: 28px 34px;
            margin-bottom: 18px;
            box-shadow: 0 12px 28px rgba(10, 31, 58, 0.18);
        }
        .hero-title {font-size: 2.15rem; font-weight: 800; line-height: 1.15; margin-bottom: 8px;}
        .hero-subtitle {font-size: 1.05rem; opacity: 0.92; line-height: 1.55; max-width: 980px;}
        .soft-card {
            background: #FFFFFF;
            border: 1px solid #E4EAF2;
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
            margin-bottom: 14px;
        }
        .section-title {font-size: 1.45rem; font-weight: 750; color: #0B1F3A; margin: 0.6rem 0 0.4rem 0;}
        .small-muted {color: #5B6677; font-size: 0.92rem; line-height: 1.45;}
        .metric-note {font-size: 0.9rem; color: #4B5563;}
        .success-box {
            border-left: 5px solid #0E7C66;
            background: #F0FDF9;
            padding: 14px 18px;
            border-radius: 12px;
        }
        .warning-box {
            border-left: 5px solid #C97A00;
            background: #FFF8EA;
            padding: 14px 18px;
            border-radius: 12px;
        }
        .equation-box {
            border: 1px solid #D7E3F3;
            border-radius: 16px;
            background: #F8FBFF;
            padding: 18px 22px;
            margin: 12px 0 18px 0;
        }
        div[data-testid="stMetricValue"] {font-size: 1.65rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Loading functions
# =============================================================================
@st.cache_data(show_spinner=False)
def load_schema() -> Dict[str, Any]:
    if SCHEMA_FILE.exists():
        with open(SCHEMA_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "target": TARGET_COLUMN,
        "target_transform": "log1p during training; use expm1(model.predict(X)) for kN prediction",
        "final_scientific_model_features": list(DEFAULT_NUMERIC_VALUES.keys()) + list(CATEGORY_OPTIONS.keys()),
        "categorical_features_final_scientific_model": list(CATEGORY_OPTIONS.keys()),
        "n_training_samples_final": 1037,
    }


@st.cache_data(show_spinner=False)
def load_feature_names() -> List[str]:
    schema = load_schema()
    if "final_scientific_model_features" in schema:
        return list(schema["final_scientific_model_features"])
    if FEATURES_FILE.exists():
        df = pd.read_csv(FEATURES_FILE)
        first_col = df.columns[0]
        return df[first_col].dropna().astype(str).tolist()
    return list(DEFAULT_NUMERIC_VALUES.keys()) + list(CATEGORY_OPTIONS.keys())


@st.cache_data(show_spinner=False)
def load_categorical_features() -> List[str]:
    schema = load_schema()
    return list(schema.get("categorical_features_final_scientific_model", list(CATEGORY_OPTIONS.keys())))


@st.cache_resource(show_spinner=False)
def load_model() -> CatBoostRegressor:
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}. Upload FINAL_SCIENTIFIC_MODEL_FULL_ENGINEERING.cbm into the model/ folder."
        )
    model = CatBoostRegressor()
    model.load_model(str(MODEL_FILE))
    return model


@st.cache_data(show_spinner=False)
def load_template_dataframe() -> pd.DataFrame:
    features = load_feature_names()
    cats = load_categorical_features()
    if TEMPLATE_FILE.exists():
        df = pd.read_csv(TEMPLATE_FILE)
        # Ensure exact required order.
        for col in features:
            if col not in df.columns:
                df[col] = "Unknown" if col in cats else np.nan
        return df[features]
    row = {}
    for col in features:
        row[col] = "Unknown" if col in cats else DEFAULT_NUMERIC_VALUES.get(col, np.nan)
    return pd.DataFrame([row], columns=features)


# =============================================================================
# Utility functions
# =============================================================================
def normalize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def find_figure(filename: str) -> Optional[Path]:
    """Find a figure using several common repository layouts."""
    candidates = [
        FIGURES_DIR / filename,
        ASSETS_DIR / filename,
        ROOT / filename,
        ROOT / "figures" / filename,
        ROOT / "cfs_catboost_outputs" / "figures" / filename,
        ROOT / "symbolic_cfs_outputs" / "figures" / filename,
        ROOT / "code_vs_symbolic_outputs" / "figures" / filename,
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def show_optional_figure(filename: str, caption: str, use_container_width: bool = True) -> None:
    fig_path = find_figure(filename)
    if fig_path is not None:
        st.image(str(fig_path), caption=caption, use_container_width=use_container_width)
    else:
        st.info(f"Optional figure not found: `{filename}`. Add it to `assets/figures/` to display it here.")


def to_csv_download(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def clean_prediction_input(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Return a model-ready dataframe and a list of validation messages."""
    features = load_feature_names()
    cats = load_categorical_features()
    messages: List[str] = []
    X = df.copy()

    # Add missing columns to allow the user to see a complete error list.
    missing = [c for c in features if c not in X.columns]
    if missing:
        messages.append("Missing required columns: " + ", ".join(missing))
        for col in missing:
            X[col] = "Unknown" if col in cats else np.nan

    # Reorder exactly as training schema.
    X = X[features].copy()

    for col in features:
        if col in cats:
            X[col] = X[col].fillna("Unknown").astype(str).replace({"nan": "Unknown", "None": "Unknown", "": "Unknown"})
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    missing_numeric = [col for col in features if col not in cats and X[col].isna().any()]
    if missing_numeric:
        messages.append(
            "Some numeric inputs are missing or non-numeric: " + ", ".join(missing_numeric[:12]) + (" ..." if len(missing_numeric) > 12 else "")
        )

    return X, messages


def predict_capacity(df: pd.DataFrame) -> np.ndarray:
    model = load_model()
    X, messages = clean_prediction_input(df)
    hard_missing = [msg for msg in messages if msg.startswith("Missing required columns")]
    if hard_missing:
        raise ValueError("; ".join(hard_missing))
    log_pred = model.predict(X)
    pred_kn = np.expm1(log_pred)
    pred_kn = np.maximum(pred_kn, 0.0)
    return pred_kn


def compute_metrics(y_true: Iterable[float], y_pred: Iterable[float]) -> Dict[str, float]:
    y_true = np.asarray(list(y_true), dtype=float)
    y_pred = np.asarray(list(y_pred), dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0)
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    if len(y_true) == 0:
        return {}
    err = y_true - y_pred
    ape = np.abs(err / y_true) * 100.0
    return {
        "n": float(len(y_true)),
        "R²": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
        "RMSE (kN)": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE (kN)": float(mean_absolute_error(y_true, y_pred)),
        "MAPE (%)": float(np.mean(ape)),
        "Within ±10%": float(np.mean(ape <= 10.0) * 100.0),
        "Within ±20%": float(np.mean(ape <= 20.0) * 100.0),
        "Mean Ptest/Ppred": float(np.mean(y_true / np.maximum(y_pred, 1e-9))),
    }


def metrics_to_dataframe(metrics: Dict[str, float], label: str = "Uploaded batch") -> pd.DataFrame:
    if not metrics:
        return pd.DataFrame()
    return pd.DataFrame([{**{"Model": label}, **metrics}])


def dataframe_from_upload(uploaded_file: Any) -> pd.DataFrame:
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(uploaded_file)
    if name.endswith(".xlsx") or name.endswith(".xls"):
        return pd.read_excel(uploaded_file)
    raise ValueError("Unsupported file format. Upload a CSV or Excel file.")


def display_metric_cards(row: pd.Series, prefix: str = "") -> None:
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(prefix + "R²", f"{row['R²']:.3f}")
    c2.metric("RMSE", f"{row['RMSE (kN)']:.2f} kN")
    c3.metric("MAE", f"{row['MAE (kN)']:.2f} kN")
    c4.metric("MAPE", f"{row['MAPE (%)']:.2f}%")
    c5.metric("Within ±20%", f"{row['Within ±20%']:.1f}%")


# =============================================================================
# Scientific content blocks
# =============================================================================
def render_header() -> None:
    st.markdown(
        """
        <div class="hero-box">
          <div class="hero-title">CFS Built-up Column Axial Capacity Predictor</div>
          <div class="hero-subtitle">
            Engineering-augmented CatBoost deployment for predicting the experimental axial capacity
            of cold-formed steel built-up columns. The app uses the final trained scientific model,
            DSM-related engineering features, and an academic results dashboard for model validation,
            SHAP interpretation, symbolic equation comparison, and code-equation benchmarking.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_scientific_note() -> None:
    st.markdown(
        """
        <div class="warning-box">
        <b>Engineering validity note.</b> This application is a research deployment of a trained machine learning model.
        Predictions should be used within the range of the original experimental CFS built-up column database and should
        not replace code-based structural design checks without independent engineering verification.
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# Pages
# =============================================================================
def page_predict_single() -> None:
    render_header()
    st.markdown('<div class="section-title">Single-Sample Prediction</div>', unsafe_allow_html=True)
    st.write(
        "Enter the engineering-augmented input variables used by the final CatBoost model. "
        "The model predicts the experimental axial capacity, denoted as **Ptest(kN)**."
    )

    features = load_feature_names()
    cats = load_categorical_features()
    input_values: Dict[str, Any] = {}

    with st.form("single_prediction_form"):
        for group_name, group_features in FEATURE_GROUPS.items():
            visible_features = [f for f in group_features if f in features]
            if not visible_features:
                continue
            with st.expander(group_name, expanded=(group_name in ["Geometry and dimensions", "Material and yield capacity", "Categorical engineering descriptors"])):
                cols = st.columns(3)
                for i, feature in enumerate(visible_features):
                    with cols[i % 3]:
                        if feature in cats:
                            options = CATEGORY_OPTIONS.get(feature, ["Unknown"])
                            default = "Unknown"
                            if feature == "Section_Types":
                                default = "O-2C"
                            elif feature == "Sections_Category":
                                default = "Open"
                            elif feature == "BC":
                                default = "Fixed"
                            elif feature == "Failure Mode_S":
                                default = "L"
                            elif feature == "CFM":
                                default = "LG"
                            elif feature == "Failure Mode_b":
                                default = "L"
                            index = options.index(default) if default in options else 0
                            input_values[feature] = st.selectbox(feature, options=options, index=index, key=f"single_{normalize_filename(feature)}")
                        else:
                            default_value = float(DEFAULT_NUMERIC_VALUES.get(feature, 0.0))
                            step = 1.0
                            if any(token in feature for token in ["λ", "KL", "a/ri", "t(mm)"]):
                                step = 0.01
                            input_values[feature] = st.number_input(
                                feature,
                                value=default_value,
                                step=step,
                                format="%.6f",
                                key=f"single_{normalize_filename(feature)}",
                            )

        st.markdown("### Optional validation value")
        use_test_value = st.checkbox("I have an experimental Ptest value for comparison", value=False)
        experimental_value = None
        if use_test_value:
            experimental_value = st.number_input("Experimental Ptest(kN)", min_value=0.0, value=123.75, step=1.0, format="%.4f")

        submitted = st.form_submit_button("Predict axial capacity", use_container_width=True)

    if submitted:
        df = pd.DataFrame([input_values], columns=features)
        X, validation_messages = clean_prediction_input(df)
        if validation_messages:
            for msg in validation_messages:
                st.warning(msg)
        try:
            pred = predict_capacity(X)[0]
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Predicted axial capacity", f"{pred:.2f} kN")
        if "PDSM_s(kN)" in df.columns and pd.notna(df.loc[0, "PDSM_s(kN)"]) and float(df.loc[0, "PDSM_s(kN)"]) > 0:
            dsm = float(df.loc[0, "PDSM_s(kN)"])
            c2.metric("DSM baseline PDSM_s", f"{dsm:.2f} kN")
            c3.metric("Prediction / DSM", f"{pred / dsm:.3f}")
        if experimental_value is not None and experimental_value > 0:
            err = experimental_value - pred
            ape = abs(err / experimental_value) * 100.0
            c4.metric("Absolute percentage error", f"{ape:.2f}%")
            st.markdown(
                f"""
                <div class="success-box">
                <b>Comparison with experiment:</b> Ptest = {experimental_value:.2f} kN, predicted = {pred:.2f} kN,
                error = {err:.2f} kN, absolute percentage error = {ape:.2f}%.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("Show model input row", expanded=False):
            st.dataframe(X, use_container_width=True)

    render_scientific_note()


def page_batch_prediction() -> None:
    render_header()
    st.markdown('<div class="section-title">Batch Prediction from CSV or Excel</div>', unsafe_allow_html=True)
    st.write(
        "Upload a file containing the required engineering features. The app will return predicted axial capacity values "
        "for all rows. If the file also includes Ptest(kN), the app will calculate validation metrics automatically."
    )

    template_df = load_template_dataframe()
    st.download_button(
        "Download input template CSV",
        data=to_csv_download(template_df),
        file_name="cfs_capacity_input_template.csv",
        mime="text/csv",
        use_container_width=True,
    )

    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx", "xls"])
    if uploaded_file is None:
        st.info("Upload a file to run batch prediction. The required feature names must match the model schema exactly.")
        return

    try:
        data = dataframe_from_upload(uploaded_file)
    except Exception as exc:
        st.error(str(exc))
        return

    st.markdown("### Uploaded data preview")
    st.dataframe(data.head(30), use_container_width=True)

    features = load_feature_names()
    missing = [c for c in features if c not in data.columns]
    if missing:
        st.error("The uploaded file is missing required feature columns.")
        st.code("\n".join(missing), language="text")
        return

    X, validation_messages = clean_prediction_input(data)
    if validation_messages:
        for msg in validation_messages:
            if msg.startswith("Some numeric"):
                st.warning(msg)
            else:
                st.error(msg)
                return

    if st.button("Run batch prediction", use_container_width=True):
        try:
            preds = predict_capacity(X)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            return

        output = data.copy()
        output["Predicted_Ptest_kN_CatBoost"] = preds

        if "PDSM_s(kN)" in output.columns:
            output["CatBoost_to_DSM_ratio"] = output["Predicted_Ptest_kN_CatBoost"] / pd.to_numeric(output["PDSM_s(kN)"], errors="coerce").replace(0, np.nan)

        if TARGET_COLUMN in output.columns:
            y_true = pd.to_numeric(output[TARGET_COLUMN], errors="coerce")
            metrics = compute_metrics(y_true, preds)
            metrics_df = metrics_to_dataframe(metrics, label="Uploaded batch CatBoost")
            st.markdown("### Batch validation metrics")
            st.dataframe(metrics_df, use_container_width=True)
            if metrics:
                mrow = metrics_df.iloc[0]
                display_metric_cards(mrow)

                scatter = pd.DataFrame({"Experimental Ptest(kN)": y_true, "Predicted Ptest(kN)": preds}).dropna()
                fig = px.scatter(
                    scatter,
                    x="Experimental Ptest(kN)",
                    y="Predicted Ptest(kN)",
                    title="Uploaded Batch: Experimental vs Predicted Axial Capacity",
                    opacity=0.75,
                )
                min_v = float(min(scatter.min())) if len(scatter) else 0.0
                max_v = float(max(scatter.max())) if len(scatter) else 1.0
                fig.add_trace(go.Scatter(x=[min_v, max_v], y=[min_v, max_v], mode="lines", name="y = x"))
                fig.update_layout(height=580)
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Prediction output")
        st.dataframe(output, use_container_width=True)
        st.download_button(
            "Download predictions CSV",
            data=to_csv_download(output),
            file_name="cfs_catboost_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )


def page_results_dashboard() -> None:
    render_header()
    st.markdown('<div class="section-title">Results Dashboard</div>', unsafe_allow_html=True)
    st.write(
        "This dashboard summarizes the validated research results: CatBoost model performance, DSM comparison, "
        "symbolic equation performance, and benchmark comparison with traditional design equations."
    )

    st.markdown("### Fixed 20% test-set benchmark")
    display_metric_cards(FIXED_TEST_METRICS.iloc[0], prefix="CatBoost ")
    st.dataframe(FIXED_TEST_METRICS, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_rmse = px.bar(
            FIXED_TEST_METRICS.sort_values("RMSE (kN)", ascending=True),
            x="Model",
            y="RMSE (kN)",
            text="R²",
            title="RMSE comparison on fixed 20% test set",
        )
        fig_rmse.update_layout(xaxis_tickangle=-35, height=520)
        st.plotly_chart(fig_rmse, use_container_width=True)
    with c2:
        fig_mape = px.bar(
            FIXED_TEST_METRICS.sort_values("MAPE (%)", ascending=True),
            x="Model",
            y="MAPE (%)",
            text="MAPE (%)",
            title="MAPE comparison on fixed 20% test set",
        )
        fig_mape.update_layout(xaxis_tickangle=-35, height=520)
        st.plotly_chart(fig_mape, use_container_width=True)

    st.markdown("### Full-dataset verification")
    st.dataframe(FULL_DATASET_METRICS, use_container_width=True)

    st.markdown("### Research figures")
    tabs = st.tabs(["Model", "SHAP", "Symbolic equation", "Code comparison"])
    with tabs[0]:
        show_optional_figure("Fig_06_Model_Performance_Comparison.png", "Model performance comparison")
        show_optional_figure("Fig_07_Actual_vs_Predicted_CatBoost.png", "Actual vs predicted CatBoost result")
        show_optional_figure("Fig_08_Residual_Analysis_CatBoost.png", "Residual analysis")
        show_optional_figure("Fig_17_OOF_Actual_vs_Predicted_AllSamples_n1037.png", "Full-dataset verification")
    with tabs[1]:
        show_optional_figure("Fig_09_SHAP_Summary_Beeswarm.png", "SHAP summary beeswarm")
        show_optional_figure("Fig_10_SHAP_Global_Bar.png", "SHAP global feature importance")
        show_optional_figure("Fig_11_SHAP_Dependence_Lambda.png", "SHAP dependence on lambda")
    with tabs[2]:
        show_optional_figure("SYM_01_Actual_vs_Predicted_Proposed_Symbolic_Test.png", "Proposed symbolic equation on fixed test set")
        show_optional_figure("SYM_05_Pareto_Complexity_vs_MAPE.png", "PySR/NSGA-III Pareto complexity versus MAPE")
        show_optional_figure("SYM_08_Full_Metrics_Table_Code_ML_Symbolic.png", "Full metrics table: code, ML, symbolic")
    with tabs[3]:
        show_optional_figure("COMP_01_Fixed_20Percent_Test_Metrics_Table.png", "Fixed 20% test metrics table")
        show_optional_figure("COMP_03A_RMSE_Comparison_Fixed_Test.png", "RMSE comparison")
        show_optional_figure("COMP_03B_MAPE_Comparison_Fixed_Test.png", "MAPE comparison")
        show_optional_figure("COMP_04_Actual_vs_Predicted_Grid_Fixed_Test.png", "Actual vs predicted comparison grid")
        show_optional_figure("COMP_07_Strength_Reduction_Curves_PoverPy_vs_Lambda.png", "Strength reduction curves")
        show_optional_figure("COMP_12_RMSE_Improvement_over_DSM_Fixed_Test.png", "RMSE improvement over DSM")


def page_equations_and_codes() -> None:
    render_header()
    st.markdown('<div class="section-title">Symbolic Equation and Code Benchmarking</div>', unsafe_allow_html=True)
    st.write(
        "The proposed symbolic equation is an interpretable DSM-correction equation. It was compared with DSM, SSRC, "
        "AISC-LRFD, ECP-2008 approximate formulation, ECP-2012, and EC3 buckling curves."
    )

    st.markdown("### Proposed symbolic DSM-correction equation")
    st.markdown(
        r"""
        <div class="equation-box">
        The final symbolic prediction is written as:<br><br>
        \[P_{symbolic}=P_{DSM,s}\exp\left(\operatorname{clip}(a f(x)+b,-3,3)\right)\]
        with \(a=0.637318\) and \(b=0.016447\).<br><br>
        \[f(x)=\sqrt{\frac{FS}{h}}\left[2.485827\left(\frac{t}{h}\right)-0.059422955-
        \frac{0.0010968572\,closed^2}{(b/h)^4}\right]+
        \left(\frac{P_{DSM,s}}{P_y}-0.778663\right)^2\]
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Compared equations")
    equations_table = pd.DataFrame(
        [
            ["DSM baseline", "Direct Strength Method", "United States / AISI-oriented CFS design method", "PDSM_s(kN) from the database"],
            ["SSRC curve", "Column strength curve", "United States research background; adopted historically in AISC-related column curves", "Piecewise function of lambda_c"],
            ["AISC-LRFD", "Steel column curve", "United States", "0.658^(lambda_c²) or 0.877/lambda_c²"],
            ["ECP-2008 approx.", "Stress-based approximate equation", "Egypt", "Implemented from available note-based formulation"],
            ["ECP-2012", "Egyptian LRFD column equation", "Egypt", "1 - 0.384 lambda_c² or 0.648/lambda_c²"],
            ["EC3 alpha=0.21", "Eurocode 3 buckling curve", "Europe", "Strong-axis style curve"],
            ["EC3 alpha=0.34", "Eurocode 3 buckling curve", "Europe", "Weak-axis style curve"],
            ["Proposed symbolic", "DSM-correction symbolic equation", "This research", "Uses DSM baseline plus key CFS built-up descriptors"],
            ["CatBoost final", "Machine learning benchmark", "This research", "Final engineering-augmented model"],
        ],
        columns=["Model / equation", "Type", "Origin", "Implementation note"],
    )
    st.dataframe(equations_table, use_container_width=True)

    st.markdown("### Final benchmark")
    st.dataframe(FIXED_TEST_METRICS, use_container_width=True)
    show_optional_figure("equations_compared_and_benchmark_results.png", "Equations compared and benchmark results")
    show_optional_figure("COMP_07_Strength_Reduction_Curves_PoverPy_vs_Lambda.png", "Code-equation and symbolic strength reduction curves")


def page_methodology() -> None:
    render_header()
    st.markdown('<div class="section-title">Methodology</div>', unsafe_allow_html=True)
    st.write(
        "The workflow begins with an experimental database of CFS built-up columns and ends with a deployed predictive "
        "tool, SHAP interpretation, symbolic equation, and code-equation benchmarking."
    )

    show_optional_figure("research_workflow_methodology_diagram.png", "Proposed research workflow")
    show_optional_figure("catboost_model_training_workflow_infographic.png", "CatBoost training and validation workflow")

    st.markdown("### Model input schema")
    schema = load_schema()
    features = load_feature_names()
    cats = load_categorical_features()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Final training samples", f"{schema.get('n_training_samples_final', 1037)}")
    c2.metric("Input features", f"{len(features)}")
    c3.metric("Categorical features", f"{len(cats)}")
    c4.metric("Predicted quantity", "Ptest(kN)")

    features_df = pd.DataFrame({"Feature": features, "Type": ["Categorical" if f in cats else "Numeric" for f in features]})
    st.dataframe(features_df, use_container_width=True)

    if README_FILE.exists():
        with st.expander("Model README", expanded=False):
            st.text(README_FILE.read_text(encoding="utf-8", errors="ignore"))

    st.markdown("### Evaluation protocol")
    st.markdown(
        r"""
        - The final model predicts the experimental axial capacity \(P_{test}\) in kN.
        - The training target was transformed using `log1p`; deployment converts back using `expm1`.
        - A fixed 20% test set was used for fair comparison between CatBoost, DSM, code equations, and the proposed symbolic equation.
        - Metrics include \(R^2\), RMSE, MAE, MAPE, and percentages within ±10% and ±20% error.
        """
    )


def page_about() -> None:
    render_header()
    st.markdown('<div class="section-title">About this Research App</div>', unsafe_allow_html=True)
    st.markdown(
        """
        This application deploys the final engineering-augmented CatBoost model developed for the research topic:

        **Machine Learning-Based Prediction of Axial Capacity of Cold-Formed Steel Built-up Columns**

        The application is designed for academic demonstration and research validation. It combines:

        1. **Single-sample prediction** for one CFS built-up column.
        2. **Batch prediction** using CSV or Excel input files.
        3. **Model validation results** including CatBoost, DSM, symbolic regression, and code-equation benchmarks.
        4. **SHAP interpretation figures** for transparent machine-learning analysis.
        5. **Symbolic DSM-correction equation** for interpretable engineering comparison.
        """
    )

    st.markdown("### Required repository files")
    req = pd.DataFrame(
        [
            ["model/FINAL_SCIENTIFIC_MODEL_FULL_ENGINEERING.cbm", "Required", "Final trained CatBoost model"],
            ["model/deployment_schema.json", "Required", "Feature schema and training metadata"],
            ["model/deployment_engineering_features.csv", "Required", "Authoritative input feature list"],
            ["model/gui_input_template_engineering.csv", "Recommended", "Batch prediction input template"],
            ["assets/figures/*.png", "Optional", "Research result figures displayed in dashboard"],
        ],
        columns=["File", "Status", "Purpose"],
    )
    st.dataframe(req, use_container_width=True)

    render_scientific_note()


# =============================================================================
# Main app router
# =============================================================================
def main() -> None:
    apply_style()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select page",
        [
            "Single Prediction",
            "Batch Prediction",
            "Results Dashboard",
            "Equations and Codes",
            "Methodology",
            "About",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Model status")
    if MODEL_FILE.exists():
        st.sidebar.success("Model file found")
    else:
        st.sidebar.error("Model file missing")
    if SCHEMA_FILE.exists():
        st.sidebar.success("Schema file found")
    else:
        st.sidebar.warning("Schema file missing; fallback schema will be used")

    schema = load_schema()
    st.sidebar.caption(f"Training samples: {schema.get('n_training_samples_final', 1037)}")
    st.sidebar.caption("Target: Ptest(kN)")
    st.sidebar.caption("Target transform: log1p → expm1")

    try:
        # Load once to expose early deployment errors.
        _ = load_feature_names()
    except Exception as exc:
        st.sidebar.error(f"Feature schema error: {exc}")

    if page == "Single Prediction":
        page_predict_single()
    elif page == "Batch Prediction":
        page_batch_prediction()
    elif page == "Results Dashboard":
        page_results_dashboard()
    elif page == "Equations and Codes":
        page_equations_and_codes()
    elif page == "Methodology":
        page_methodology()
    elif page == "About":
        page_about()


if __name__ == "__main__":
    main()
