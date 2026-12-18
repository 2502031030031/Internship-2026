"""Single-file Streamlit application for Credit Card Fraud Detection."""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Credit Card Fraud Detection 2026",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

TARGET_COL = "is_fraud"
ID_COL = "transaction_id"

CATEGORICAL_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
]

BOOLEAN_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

NUMERIC_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "day_of_week",
    "merchant_risk_score",
    "prior_disputes",
]

FEATURE_COLS = NUMERIC_COLS + BOOLEAN_COLS + CATEGORICAL_COLS

DAY_LABELS = {
    0: "Monday (0)",
    1: "Tuesday (1)",
    2: "Wednesday (2)",
    3: "Thursday (3)",
    4: "Friday (4)",
    5: "Saturday (5)",
    6: "Sunday (6)",
}


def find_default_csv() -> Path | None:
    """Locate credit_card_fraud_2026.csv beside app.py or in Downloads."""
    candidates = [
        Path(__file__).resolve().parent / "credit_card_fraud_2026.csv",
        Path.home() / "Downloads" / "credit_card_fraud_2026.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select and cast model input columns consistently."""
    features = df[FEATURE_COLS].copy()
    for col in BOOLEAN_COLS:
        if features[col].dtype == object:
            features[col] = (
                features[col].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
            )
        features[col] = features[col].astype(int)
    for col in NUMERIC_COLS:
        features[col] = pd.to_numeric(features[col], errors="coerce").fillna(0.0)
    for col in CATEGORICAL_COLS:
        features[col] = features[col].astype(str)
    return features


@st.cache_data(show_spinner=False)
def load_dataset(csv_path_str: str | None, uploaded_bytes: bytes | None) -> pd.DataFrame:
    """Load the training dataset from disk or an uploaded CSV."""
    if uploaded_bytes is not None:
        from io import BytesIO

        df = pd.read_csv(BytesIO(uploaded_bytes))
    elif csv_path_str:
        df = pd.read_csv(csv_path_str)
    else:
        raise FileNotFoundError("Dataset CSV file not found.")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Build scikit-learn preprocessing transformer for numeric, boolean, and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLS + BOOLEAN_COLS),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
        ]
    )


@st.cache_resource(show_spinner="Training fraud detection models...")
def train_all_models(df: pd.DataFrame) -> dict:
    """Train and evaluate candidate models on a stratified 80/20 split."""
    X = prepare_features(df)
    y = df[TARGET_COL].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    specs = {
        "Logistic Regression (Calibrated)": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=120, class_weight="balanced_subsample", random_state=42, n_jobs=1
        ),
    }

    trained = {}
    for name, clf in specs.items():
        pipe = Pipeline([("pre", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        prec_curve, rec_curve, thr_curve = precision_recall_curve(y_test, y_prob)
        f1_curve = 2 * prec_curve[:-1] * rec_curve[:-1] / (prec_curve[:-1] + rec_curve[:-1] + 1e-9)
        best_idx = int(np.argmax(f1_curve)) if len(f1_curve) > 0 else 0
        best_thr = float(thr_curve[best_idx]) if len(thr_curve) > 0 else 0.5

        trained[name] = {
            "pipeline": pipe,
            "y_test": y_test.to_numpy(),
            "y_prob": y_prob,
            "roc_auc": float(roc_auc_score(y_test, y_prob)),
            "pr_auc": float(average_precision_score(y_test, y_prob)),
            "best_threshold": float(np.clip(best_thr, 0.05, 0.95)),
        }

    return {
        "models": trained,
        "feature_options": {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in CATEGORICAL_COLS},
        "medians": {col: float(df[col].median()) for col in NUMERIC_COLS},
    }


def compute_threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
    """Compute binary classification metrics at the chosen probability threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred),
        "flagged_rate": float(y_pred.mean()),
    }


def clean_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer output names into readable labels."""
    return raw_name.replace("num__", "").replace("cat__", "").replace("_", " ")


def explain_single_prediction(pipeline: Pipeline, row_df: pd.DataFrame) -> pd.DataFrame | None:
    """Return top per-feature contributions for linear models or global importances for tree models."""
    pre = pipeline.named_steps["pre"]
    clf = pipeline.named_steps["clf"]
    feature_names = [clean_feature_name(n) for n in pre.get_feature_names_out()]

    if hasattr(clf, "coef_"):
        transformed = pre.transform(row_df)[0]
        contribs = transformed * clf.coef_[0]
        exp_df = pd.DataFrame({"Feature": feature_names, "Contribution": contribs})
        exp_df = exp_df[exp_df["Contribution"].abs() > 1e-6]
        exp_df = exp_df.reindex(exp_df["Contribution"].abs().sort_values(ascending=False).index).head(12)
        return exp_df.sort_values("Contribution")

    if hasattr(clf, "feature_importances_"):
        imp_df = pd.DataFrame({"Feature": feature_names, "Importance": clf.feature_importances_})
        return imp_df.sort_values("Importance", ascending=False).head(12).sort_values("Importance")

    return None


def row_to_defaults(row: pd.Series) -> dict:
    """Convert a dataset row into form-state defaults."""
    return {
        "amount_usd": float(row["amount_usd"]),
        "merchant_category": str(row["merchant_category"]),
        "card_type": str(row["card_type"]),
        "auth_method": str(row["auth_method"]),
        "channel": str(row["channel"]),
        "device_type": str(row["device_type"]),
        "is_foreign_transaction": bool(row["is_foreign_transaction"]),
        "hours_since_last_txn": float(row["hours_since_last_txn"]),
        "txn_count_last_24h": int(row["txn_count_last_24h"]),
        "distance_from_home_km": float(row["distance_from_home_km"]),
        "card_age_months": int(row["card_age_months"]),
        "customer_age": int(row["customer_age"]),
        "account_balance_usd": float(row["account_balance_usd"]),
        "is_new_merchant": bool(row["is_new_merchant"]),
        "used_vpn": bool(row["used_vpn"]),
        "ip_country_mismatch": bool(row["ip_country_mismatch"]),
        "billing_shipping_mismatch": bool(row["billing_shipping_mismatch"]),
        "cvv_retry_count": int(row["cvv_retry_count"]),
        "velocity_score": float(row["velocity_score"]),
        "time_of_day_hour": int(row["time_of_day_hour"]),
        "day_of_week": int(row["day_of_week"]),
        "is_ai_generated_scam_attempt": bool(row["is_ai_generated_scam_attempt"]),
        "merchant_risk_score": float(row["merchant_risk_score"]),
        "prior_disputes": int(row["prior_disputes"]),
    }


def apply_form_state(values: dict) -> None:
    """Write preset transaction values into Streamlit session_state widget keys."""
    for key, val in values.items():
        st.session_state[f"inp_{key}"] = val


def inject_styles() -> None:
    """Apply subtle custom styling for cards and risk badges."""
    st.markdown(
        """
        <style>
        .risk-card {
            padding: 1.15rem 1.35rem;
            border-radius: 12px;
            border: 1px solid rgba(128, 128, 128, 0.25);
            margin-bottom: 0.75rem;
        }
        .risk-high {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.16), rgba(185, 28, 28, 0.08));
            border-left: 6px solid #ef4444;
        }
        .risk-med {
            background: linear-gradient(135deg, rgba(245, 158, 11, 0.16), rgba(217, 119, 6, 0.08));
            border-left: 6px solid #f59e0b;
        }
        .risk-low {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(5, 150, 105, 0.08));
            border-left: 6px solid #10b981;
        }
        .risk-title {
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()

    st.title("🛡️ Credit Card Fraud Detection System")
    st.caption(
        "Single-file Streamlit ML application trained on `credit_card_fraud_2026.csv` "
        "for real-time transaction scoring, batch CSV screening, and fraud analytics."
    )

    with st.sidebar:
        st.header("⚙️ Model & Data Controls")
        default_csv = find_default_csv()
        uploaded_train = st.file_uploader(
            "Optional: Upload training CSV",
            type=["csv"],
            help="Uses credit_card_fraud_2026.csv automatically if present in the folder.",
        )

        if uploaded_train is None and default_csv is None:
            st.error("Could not find `credit_card_fraud_2026.csv`. Please upload it above.")
            st.stop()

        if uploaded_train is not None:
            df = load_dataset(None, uploaded_train.getvalue())
            st.success(f"Loaded uploaded dataset ({len(df):,} rows)")
        else:
            df = load_dataset(str(default_csv), None)
            st.info(f"Dataset: `{default_csv.name}` ({len(df):,} rows)")

        required = set(FEATURE_COLS + [TARGET_COL])
        missing = sorted(required - set(df.columns))
        if missing:
            st.error(f"Dataset is missing required columns: {', '.join(missing)}")
            st.stop()

        artifacts = train_all_models(df)
        model_names = list(artifacts["models"].keys())
        selected_model_name = st.selectbox("Active Detection Model", model_names, index=0)
        active_bundle = artifacts["models"][selected_model_name]

        if "active_model_prev" not in st.session_state:
            st.session_state["active_model_prev"] = selected_model_name
            st.session_state["threshold_slider"] = round(active_bundle["best_threshold"], 2)
        elif st.session_state["active_model_prev"] != selected_model_name:
            st.session_state["active_model_prev"] = selected_model_name
            st.session_state["threshold_slider"] = round(active_bundle["best_threshold"], 2)

        threshold = st.slider(
            "Fraud Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            step=0.01,
            key="threshold_slider",
            help="Transactions with predicted fraud probability >= threshold are flagged as Fraud.",
        )
        if st.button("Reset to F1-Optimal Threshold", use_container_width=True):
            st.session_state["threshold_slider"] = round(active_bundle["best_threshold"], 2)
            st.rerun()

        st.divider()
        st.caption(
            f"**Class Balance:** {(df[TARGET_COL] == 1).sum():,} fraud / "
            f"{len(df):,} total ({df[TARGET_COL].mean() * 100:.2f}%)"
        )

    active_metrics = compute_threshold_metrics(
        active_bundle["y_test"], active_bundle["y_prob"], threshold
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total Transactions", f"{len(df):,}")
    k2.metric("Known Fraud Cases", f"{int(df[TARGET_COL].sum()):,}", f"{df[TARGET_COL].mean()*100:.2f}%")
    k3.metric("Test ROC-AUC", f"{active_bundle['roc_auc']:.3f}")
    k4.metric("Test PR-AUC", f"{active_bundle['pr_auc']:.3f}")
    k5.metric("F1 @ Threshold", f"{active_metrics['f1']:.3f}", f"Recall {active_metrics['recall']*100:.1f}%")

    tab_predict, tab_batch, tab_perf, tab_eda = st.tabs(
        [
            "🔍 Single Transaction Prediction",
            "📂 Batch CSV Screening",
            "📊 Model Performance & Drivers",
            "📈 Fraud Dataset Explorer",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Single Transaction Prediction
    # ------------------------------------------------------------------
    with tab_predict:
        st.subheader("Predict Fraud Risk for a Transaction")

        legit_row = df[df[TARGET_COL] == 0].iloc[0]
        fraud_row = df[df[TARGET_COL] == 1].iloc[0]

        if "inp_amount_usd" not in st.session_state:
            apply_form_state(row_to_defaults(legit_row))

        p1, p2, p3, p4 = st.columns(4)
        with p1:
            if st.button("✅ Load Sample Legitimate Txn", use_container_width=True):
                apply_form_state(row_to_defaults(legit_row))
                st.rerun()
        with p2:
            if st.button("🚨 Load Sample Fraud Txn", use_container_width=True):
                apply_form_state(row_to_defaults(fraud_row))
                st.rerun()
        with p3:
            if st.button("🎲 Random Fraud Row", use_container_width=True):
                rand_fraud = df[df[TARGET_COL] == 1].sample(1).iloc[0]
                apply_form_state(row_to_defaults(rand_fraud))
                st.rerun()
        with p4:
            if st.button("⚡ High-Risk Scam Scenario", use_container_width=True):
                apply_form_state(
                    {
                        "amount_usd": 2450.0,
                        "merchant_category": "Gift Cards",
                        "card_type": "Visa",
                        "auth_method": "No Authentication",
                        "channel": "Online",
                        "device_type": "Windows PC",
                        "is_foreign_transaction": True,
                        "hours_since_last_txn": 0.15,
                        "txn_count_last_24h": 9,
                        "distance_from_home_km": 165.0,
                        "card_age_months": 24,
                        "customer_age": 31,
                        "account_balance_usd": 2800.0,
                        "is_new_merchant": True,
                        "used_vpn": True,
                        "ip_country_mismatch": True,
                        "billing_shipping_mismatch": True,
                        "cvv_retry_count": 3,
                        "velocity_score": 68.5,
                        "time_of_day_hour": 3,
                        "day_of_week": 6,
                        "is_ai_generated_scam_attempt": True,
                        "merchant_risk_score": 92.0,
                        "prior_disputes": 2,
                    }
                )
                st.rerun()

        opts = artifacts["feature_options"]
        with st.form("prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("##### 💳 Transaction Details")
                amount_usd = st.number_input("Amount (USD)", min_value=0.01, max_value=50000.0, step=10.0, key="inp_amount_usd")
                merchant_category = st.selectbox("Merchant Category", opts["merchant_category"], key="inp_merchant_category")
                card_type = st.selectbox("Card Type", opts["card_type"], key="inp_card_type")
                auth_method = st.selectbox("Authentication Method", opts["auth_method"], key="inp_auth_method")
                channel = st.selectbox("Channel", opts["channel"], key="inp_channel")
                device_type = st.selectbox("Device Type", opts["device_type"], key="inp_device_type")
                time_of_day_hour = st.slider("Hour of Day (0–23)", 0, 23, key="inp_time_of_day_hour")
                day_of_week = st.selectbox(
                    "Day of Week",
                    options=list(DAY_LABELS.keys()),
                    format_func=lambda d: DAY_LABELS[d],
                    key="inp_day_of_week",
                )

            with c2:
                st.markdown("##### 👤 Account & Behavioral Signals")
                customer_age = st.number_input("Customer Age", min_value=18, max_value=100, step=1, key="inp_customer_age")
                card_age_months = st.number_input("Card Age (Months)", min_value=1, max_value=240, step=1, key="inp_card_age_months")
                account_balance_usd = st.number_input("Account Balance (USD)", min_value=0.0, max_value=500000.0, step=50.0, key="inp_account_balance_usd")
                hours_since_last_txn = st.number_input("Hours Since Last Txn", min_value=0.0, max_value=500.0, step=0.5, key="inp_hours_since_last_txn")
                txn_count_last_24h = st.slider("Transactions in Last 24h", 0, 25, key="inp_txn_count_last_24h")
                distance_from_home_km = st.number_input("Distance from Home (km)", min_value=0.0, max_value=5000.0, step=1.0, key="inp_distance_from_home_km")
                velocity_score = st.slider("Velocity Score", 0.0, 100.0, step=0.5, key="inp_velocity_score")
                merchant_risk_score = st.slider("Merchant Risk Score", 0.0, 100.0, step=0.5, key="inp_merchant_risk_score")

            with c3:
                st.markdown("##### 🔐 Security & Scam Indicators")
                cvv_retry_count = st.slider("CVV Retry Count", 0, 5, key="inp_cvv_retry_count")
                prior_disputes = st.slider("Prior Disputes", 0, 10, key="inp_prior_disputes")
                is_foreign_transaction = st.checkbox("Foreign Transaction", key="inp_is_foreign_transaction")
                is_new_merchant = st.checkbox("New Merchant", key="inp_is_new_merchant")
                used_vpn = st.checkbox("Used VPN", key="inp_used_vpn")
                ip_country_mismatch = st.checkbox("IP Country Mismatch", key="inp_ip_country_mismatch")
                billing_shipping_mismatch = st.checkbox("Billing / Shipping Mismatch", key="inp_billing_shipping_mismatch")
                is_ai_generated_scam_attempt = st.checkbox("AI-Generated Scam Attempt", key="inp_is_ai_generated_scam_attempt")

            submitted = st.form_submit_button("🔎 Predict Fraud Probability", type="primary", use_container_width=True)

        input_record = {
            "amount_usd": amount_usd,
            "merchant_category": merchant_category,
            "card_type": card_type,
            "auth_method": auth_method,
            "channel": channel,
            "device_type": device_type,
            "is_foreign_transaction": is_foreign_transaction,
            "hours_since_last_txn": hours_since_last_txn,
            "txn_count_last_24h": txn_count_last_24h,
            "distance_from_home_km": distance_from_home_km,
            "card_age_months": card_age_months,
            "customer_age": customer_age,
            "account_balance_usd": account_balance_usd,
            "is_new_merchant": is_new_merchant,
            "used_vpn": used_vpn,
            "ip_country_mismatch": ip_country_mismatch,
            "billing_shipping_mismatch": billing_shipping_mismatch,
            "cvv_retry_count": cvv_retry_count,
            "velocity_score": velocity_score,
            "time_of_day_hour": time_of_day_hour,
            "day_of_week": day_of_week,
            "is_ai_generated_scam_attempt": is_ai_generated_scam_attempt,
            "merchant_risk_score": merchant_risk_score,
            "prior_disputes": prior_disputes,
        }

        if submitted or "last_prediction_run" in st.session_state:
            st.session_state["last_prediction_run"] = True
            input_df = prepare_features(pd.DataFrame([input_record]))
            prob = float(active_bundle["pipeline"].predict_proba(input_df)[0, 1])
            is_flagged = prob >= threshold

            if is_flagged:
                card_cls = "risk-high"
                verdict = "🚨 FRAUD DETECTED — Block / Step-Up Verification Recommended"
                tier = "HIGH RISK"
            elif prob >= threshold * 0.6:
                card_cls = "risk-med"
                verdict = "⚠️ ELEVATED RISK — Manual Review Recommended"
                tier = "MEDIUM RISK"
            else:
                card_cls = "risk-low"
                verdict = "✅ LEGITIMATE TRANSACTION — Safe to Approve"
                tier = "LOW RISK"

            res_left, res_right = st.columns([1.15, 1.35])
            with res_left:
                st.markdown(
                    f"""
                    <div class="risk-card {card_cls}">
                        <div class="risk-title">{verdict}</div>
                        <div><b>Model:</b> {selected_model_name} &nbsp;|&nbsp; <b>Risk Tier:</b> {tier}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                m1, m2, m3 = st.columns(3)
                m1.metric("Fraud Probability", f"{prob * 100:.2f}%")
                m2.metric("Decision Threshold", f"{threshold * 100:.1f}%")
                m3.metric("Predicted Class", "1 (Fraud)" if is_flagged else "0 (Legit)")

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=round(prob * 100, 2),
                        number={"suffix": "%"},
                        title={"text": "Fraud Risk Score (%)"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#ef4444" if is_flagged else "#10b981"},
                            "threshold": {
                                "line": {"color": "#111827", "width": 3},
                                "thickness": 0.8,
                                "value": threshold * 100,
                            },
                            "steps": [
                                {"range": [0, threshold * 60], "color": "rgba(16, 185, 129, 0.18)"},
                                {"range": [threshold * 60, threshold * 100], "color": "rgba(245, 158, 11, 0.22)"},
                                {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.22)"},
                            ],
                        },
                    )
                )
                gauge.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=10))
                st.plotly_chart(gauge, use_container_width=True)

            with res_right:
                exp_df = explain_single_prediction(active_bundle["pipeline"], input_df)
                if exp_df is not None and not exp_df.empty:
                    if "Contribution" in exp_df.columns:
                        exp_df["Direction"] = np.where(
                            exp_df["Contribution"] >= 0, "Increases Fraud Risk", "Decreases Fraud Risk"
                        )
                        fig_exp = px.bar(
                            exp_df,
                            x="Contribution",
                            y="Feature",
                            color="Direction",
                            orientation="h",
                            title="Top Risk Drivers for This Transaction (Log-Odds Contribution)",
                            color_discrete_map={
                                "Increases Fraud Risk": "#ef4444",
                                "Decreases Fraud Risk": "#10b981",
                            },
                        )
                    else:
                        fig_exp = px.bar(
                            exp_df,
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            title="Top Global Feature Importances (Selected Tree Model)",
                        )
                    fig_exp.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
                    st.plotly_chart(fig_exp, use_container_width=True)
                else:
                    st.info("Feature contribution breakdown is available for Logistic Regression and Random Forest.")

    # ------------------------------------------------------------------
    # TAB 2: Batch CSV Screening
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Fraud Screening on CSV File")
        st.write(
            "Upload any CSV containing the transaction feature columns (`transaction_id` and `is_fraud` are optional). "
            "Or preview predictions on a random sample of the loaded dataset."
        )

        batch_file = st.file_uploader("Upload CSV for Batch Prediction", type=["csv"], key="batch_uploader")
        if batch_file is not None:
            batch_raw = pd.read_csv(batch_file)
        else:
            sample_n = st.slider("No file uploaded — preview sample rows from dataset", 50, 1000, 200, step=50)
            batch_raw = df.sample(sample_n, random_state=42).copy()

        missing_batch = sorted(set(FEATURE_COLS) - set(batch_raw.columns))
        if missing_batch:
            st.error(f"Uploaded CSV is missing required feature columns: {', '.join(missing_batch)}")
        else:
            X_batch = prepare_features(batch_raw)
            batch_probs = active_bundle["pipeline"].predict_proba(X_batch)[:, 1]
            batch_preds = (batch_probs >= threshold).astype(int)

            out_df = batch_raw.copy()
            out_df["fraud_probability"] = np.round(batch_probs, 4)
            out_df["predicted_is_fraud"] = batch_preds
            out_df["risk_tier"] = np.where(
                batch_probs >= threshold,
                "High",
                np.where(batch_probs >= threshold * 0.6, "Medium", "Low"),
            )

            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Rows Screened", f"{len(out_df):,}")
            b2.metric("Flagged as Fraud", f"{int(batch_preds.sum()):,}", f"{batch_preds.mean()*100:.2f}%")
            b3.metric("Mean Fraud Prob", f"{batch_probs.mean()*100:.2f}%")
            if TARGET_COL in out_df.columns:
                actual_fraud = int(out_df[TARGET_COL].sum())
                caught = int(((out_df[TARGET_COL] == 1) & (out_df["predicted_is_fraud"] == 1)).sum())
                b4.metric("Actual Fraud Caught", f"{caught} / {actual_fraud}")
            else:
                b4.metric("Max Fraud Prob", f"{batch_probs.max()*100:.2f}%")

            show_flagged_only = st.checkbox("Show only transactions flagged as Fraud", value=False)
            display_df = out_df[out_df["predicted_is_fraud"] == 1] if show_flagged_only else out_df
            st.dataframe(
                display_df.sort_values("fraud_probability", ascending=False).head(500),
                use_container_width=True,
            )

            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Predictions CSV",
                data=csv_bytes,
                file_name="fraud_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # TAB 3: Model Performance & Drivers
    # ------------------------------------------------------------------
    with tab_perf:
        st.subheader("Model Comparison & Evaluation (20% Stratified Holdout Test Set)")

        comp_rows = []
        for m_name, bundle in artifacts["models"].items():
            m = compute_threshold_metrics(bundle["y_test"], bundle["y_prob"], threshold)
            comp_rows.append(
                {
                    "Model": m_name,
                    "ROC-AUC": round(bundle["roc_auc"], 4),
                    "PR-AUC": round(bundle["pr_auc"], 4),
                    "Optimal Threshold (F1)": round(bundle["best_threshold"], 3),
                    f"Precision @ {threshold:.2f}": round(m["precision"], 4),
                    f"Recall @ {threshold:.2f}": round(m["recall"], 4),
                    f"F1 @ {threshold:.2f}": round(m["f1"], 4),
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        col_roc, col_pr, col_cm = st.columns(3)

        with col_roc:
            fig_roc = go.Figure()
            for m_name, bundle in artifacts["models"].items():
                fpr, tpr, _ = roc_curve(bundle["y_test"], bundle["y_prob"])
                fig_roc.add_trace(
                    go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{m_name} ({bundle['roc_auc']:.3f})")
                )
            fig_roc.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random")
            )
            fig_roc.update_layout(
                title="ROC Curves",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                height=380,
                legend=dict(orientation="h", y=-0.25),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with col_pr:
            fig_pr = go.Figure()
            for m_name, bundle in artifacts["models"].items():
                prec, rec, _ = precision_recall_curve(bundle["y_test"], bundle["y_prob"])
                fig_pr.add_trace(
                    go.Scatter(x=rec, y=prec, mode="lines", name=f"{m_name} ({bundle['pr_auc']:.3f})")
                )
            fig_pr.update_layout(
                title="Precision-Recall Curves",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=380,
                legend=dict(orientation="h", y=-0.25),
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_pr, use_container_width=True)

        with col_cm:
            cm = active_metrics["cm"]
            fig_cm = px.imshow(
                cm,
                text_auto=True,
                x=["Pred: Legit (0)", "Pred: Fraud (1)"],
                y=["Actual: Legit (0)", "Actual: Fraud (1)"],
                color_continuous_scale="Blues",
                title=f"Confusion Matrix ({selected_model_name})",
            )
            fig_cm.update_layout(height=380, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_cm, use_container_width=True)

        lr_pipe = artifacts["models"]["Logistic Regression (Calibrated)"]["pipeline"]
        lr_names = [clean_feature_name(n) for n in lr_pipe.named_steps["pre"].get_feature_names_out()]
        lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
        coef_df = pd.DataFrame({"Feature": lr_names, "Weight": lr_coefs})
        coef_df["Impact"] = np.where(coef_df["Weight"] >= 0, "Increases Fraud Risk", "Decreases Fraud Risk")
        top_global = coef_df.reindex(coef_df["Weight"].abs().sort_values(ascending=False).index).head(15)
        fig_global = px.bar(
            top_global.sort_values("Weight"),
            x="Weight",
            y="Feature",
            color="Impact",
            orientation="h",
            title="Top 15 Global Fraud Predictors (Standardized Log-Odds Weights)",
            color_discrete_map={"Increases Fraud Risk": "#ef4444", "Decreases Fraud Risk": "#10b981"},
        )
        fig_global.update_layout(height=460, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_global, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Dataset Explorer
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Fraud Analysis")

        e1, e2 = st.columns(2)
        with e1:
            cat_choice = st.selectbox(
                "Analyze Fraud Rate by Category",
                CATEGORICAL_COLS + BOOLEAN_COLS,
                index=2,
            )
            grp = (
                df.groupby(cat_choice, observed=False)[TARGET_COL]
                .agg(Transactions="count", Fraud_Count="sum", Fraud_Rate="mean")
                .reset_index()
            )
            grp["Fraud_Rate_Pct"] = grp["Fraud_Rate"] * 100
            fig_cat = px.bar(
                grp.sort_values("Fraud_Rate_Pct", ascending=False),
                x=cat_choice,
                y="Fraud_Rate_Pct",
                text=grp.sort_values("Fraud_Rate_Pct", ascending=False)["Fraud_Rate_Pct"].map(lambda v: f"{v:.2f}%"),
                color="Fraud_Rate_Pct",
                color_continuous_scale="Reds",
                title=f"Fraud Rate (%) by {cat_choice}",
                hover_data=["Transactions", "Fraud_Count"],
            )
            fig_cat.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_cat, use_container_width=True)

        with e2:
            num_choice = st.selectbox(
                "Compare Distribution (Fraud vs Legitimate)",
                ["velocity_score", "merchant_risk_score", "amount_usd", "cvv_retry_count", "distance_from_home_km", "hours_since_last_txn"],
                index=0,
            )
            eda_df = df[[num_choice, TARGET_COL]].copy()
            eda_df["Class"] = np.where(eda_df[TARGET_COL] == 1, "Fraud (1)", "Legitimate (0)")
            fig_dist = px.box(
                eda_df,
                x="Class",
                y=num_choice,
                color="Class",
                color_discrete_map={"Fraud (1)": "#ef4444", "Legitimate (0)": "#10b981"},
                title=f"{num_choice} Distribution by Class",
            )
            fig_dist.update_layout(height=390, margin=dict(l=10, r=10, t=45, b=10))
            st.plotly_chart(fig_dist, use_container_width=True)

        st.markdown("##### Dataset Sample Preview")
        filter_class = st.radio("Filter Rows", ["All", "Fraud Only (1)", "Legitimate Only (0)"], horizontal=True)
        preview = df
        if filter_class == "Fraud Only (1)":
            preview = df[df[TARGET_COL] == 1]
        elif filter_class == "Legitimate Only (0)":
            preview = df[df[TARGET_COL] == 0]
        st.dataframe(preview.head(200), use_container_width=True)


if __name__ == "__main__":
    main()
