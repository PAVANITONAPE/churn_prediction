"""
streamlit_app/app.py
Interactive Streamlit dashboard for Customer Churn Prediction.

Run:
    streamlit run streamlit_app/app.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from utils.data_generator import generate_churn_dataset
from utils.preprocessing import build_feature_matrix, clean_data, engineer_features, encode_features
from utils.models import (
    train_all, evaluate_all, metrics_dataframe,
    get_feature_importance,
)

# ── Page Config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="ChurnShield — Prediction Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;700&family=Lato:wght@300;400;700&display=swap');

html, body, [class*="css"] { font-family: 'Lato', sans-serif; }

.kpi-card {
  background: linear-gradient(135deg, #1a1f2e 0%, #232a3e 100%);
  border: 1px solid #2e3a52;
  border-radius: 12px;
  padding: 1.2rem 1.5rem;
  text-align: center;
}
.kpi-label { font-size:.72rem; color:#7a8099; text-transform:uppercase; letter-spacing:.1em; font-family:'IBM Plex Mono',monospace; }
.kpi-value { font-size:2rem; font-weight:700; color:#38bdf8; font-family:'IBM Plex Mono',monospace; }
.kpi-value.good  { color:#34d399; }
.kpi-value.warn  { color:#fbbf24; }
.kpi-value.bad   { color:#f87171; }

.risk-high   { color:#f87171; font-weight:700; }
.risk-medium { color:#fbbf24; font-weight:700; }
.risk-low    { color:#34d399; font-weight:700; }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────

@st.cache_data
def load_and_train(n_samples=3000):
    df = generate_churn_dataset(n_samples, random_state=42)
    data = build_feature_matrix(df, test_size=0.20, scale=True)
    trained = train_all(data["X_train"], data["y_train"])
    results = evaluate_all(trained, data["X_test"], data["y_test"])
    return df, data, trained, results

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🛡️ ChurnShield")
    st.markdown("Customer Churn Prediction")
    st.divider()
    page = st.radio("Navigate", ["📊 Overview", "🤖 Model Comparison", "🔍 Predict Customer", "📋 Data Explorer"])
    st.divider()
    n_samples = st.slider("Dataset size", 1000, 5000, 3000, 500)
    if st.button("🔄 Retrain", use_container_width=True):
        st.cache_data.clear()

st.title("🛡️ ChurnShield — Customer Churn Prediction")

with st.spinner("Training models on synthetic telecom data…"):
    df, data, trained, results = load_and_train(n_samples)

summary = metrics_dataframe(results)
best_name = summary.iloc[0]["Model"]
best_results = results[best_name]

# ════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ════════════════════════════════════════════════════════════════════════════

if page == "📊 Overview":
    st.subheader("Dataset Overview")

    churn_rate = df["churn"].mean()
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Total Customers</div>
          <div class="kpi-value">{len(df):,}</div></div>""", unsafe_allow_html=True)
    with c2:
        cls = "bad" if churn_rate > .3 else ("warn" if churn_rate > .15 else "good")
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Churn Rate</div>
          <div class="kpi-value {cls}">{churn_rate:.1%}</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Best ROC AUC</div>
          <div class="kpi-value good">{best_results['roc_auc']:.3f}</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">Best Model</div>
          <div class="kpi-value" style="font-size:1rem;padding-top:.4rem">{best_name}</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns(2)

    with col_l:
        # Churn distribution pie
        churn_counts = df["churn"].value_counts()
        fig_pie = go.Figure(go.Pie(
            labels=["Stayed", "Churned"],
            values=[churn_counts[0], churn_counts[1]],
            hole=0.5,
            marker_colors=["#34d399", "#f87171"],
        ))
        fig_pie.update_layout(title="Churn Distribution", paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=320)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        # Churn by contract type
        contract_churn = df.groupby("contract")["churn"].mean().reset_index()
        fig_bar = px.bar(
            contract_churn, x="contract", y="churn",
            color="churn", color_continuous_scale=["#34d399", "#f87171"],
            text=contract_churn["churn"].map(lambda x: f"{x:.1%}"),
            title="Churn Rate by Contract Type",
        )
        fig_bar.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=320, coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_box = px.box(
            df, x="churn", y="tenure_months",
            color="churn",
            color_discrete_map={0: "#34d399", 1: "#f87171"},
            labels={"churn": "Churned", "tenure_months": "Tenure (months)"},
            title="Tenure vs Churn",
        )
        fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=320)
        st.plotly_chart(fig_box, use_container_width=True)

    with col_b:
        fig_scatter = px.scatter(
            df.sample(min(500, len(df))), x="tenure_months", y="monthly_charges",
            color=df.sample(min(500, len(df)))["churn"].map({0: "Stayed", 1: "Churned"}),
            color_discrete_map={"Stayed": "#34d399", "Churned": "#f87171"},
            title="Tenure vs Monthly Charges",
            opacity=0.7,
        )
        fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=320)
        st.plotly_chart(fig_scatter, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Model Comparison
# ════════════════════════════════════════════════════════════════════════════

elif page == "🤖 Model Comparison":
    st.subheader("Model Performance Comparison")
    st.dataframe(summary.style.highlight_max(axis=0, color="#1d4a2e"), use_container_width=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Metrics radar
    metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    fig_radar = go.Figure()
    colors = ["#38bdf8", "#34d399", "#f87171", "#fbbf24"]
    for i, row in summary.iterrows():
        vals = [row[m] for m in metrics]
        vals += [vals[0]]
        fig_radar.add_trace(go.Scatterpolar(
            r=vals, theta=metrics + [metrics[0]],
            fill="toself", name=row["Model"],
            line_color=colors[(i-1) % len(colors)],
            opacity=0.7,
        ))
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
        title="Model Comparison (Radar)",
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=450,
    )
    st.plotly_chart(fig_radar, use_container_width=True)

    # ROC curves
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", line=dict(dash="dash", color="#555"), name="Random"))
    for i, (name, r) in enumerate(results.items()):
        fig_roc.add_trace(go.Scatter(
            x=r["fpr"], y=r["tpr"], mode="lines",
            name=f"{name} (AUC={r['roc_auc']:.3f})",
            line=dict(color=colors[i % len(colors)], width=2),
        ))
    fig_roc.update_layout(
        title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=420,
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    # Feature importance
    st.subheader(f"Feature Importance — {best_name}")
    fi = get_feature_importance(trained[best_name], data["feature_names"])
    if not fi.empty:
        fig_fi = px.bar(
            fi.head(20), x="Importance", y="Feature",
            orientation="h", color="Importance",
            color_continuous_scale=["#1e3a5f", "#38bdf8"],
        )
        fig_fi.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0",
            height=520, yaxis={"categoryorder": "total ascending"},
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_fi, use_container_width=True)

    # Confusion matrix
    st.subheader(f"Confusion Matrix — {best_name}")
    cm = best_results["confusion_matrix"]
    fig_cm = px.imshow(
        cm, text_auto=True,
        labels=dict(x="Predicted", y="Actual"),
        x=["Stayed", "Churned"], y=["Stayed", "Churned"],
        color_continuous_scale="Blues",
    )
    fig_cm.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=350)
    st.plotly_chart(fig_cm, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Predict Customer
# ════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Predict Customer":
    st.subheader("Predict Churn for a Single Customer")

    col1, col2, col3 = st.columns(3)
    with col1:
        tenure       = st.slider("Tenure (months)", 1, 72, 12)
        monthly      = st.slider("Monthly Charges ($)", 18.0, 120.0, 75.0, 0.5)
        total        = st.number_input("Total Charges ($)", min_value=18.0, value=float(monthly * tenure))
    with col2:
        contract     = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet     = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        payment      = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
    with col3:
        gender       = st.selectbox("Gender", ["Male", "Female"])
        senior       = st.selectbox("Senior Citizen", [0, 1])
        partner      = st.selectbox("Partner", ["Yes", "No"])
        dependents   = st.selectbox("Dependents", ["Yes", "No"])

    selected_model = st.selectbox("Model to use", list(trained.keys()), index=0)

    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):
        record = {
            "tenure_months": tenure, "monthly_charges": monthly, "total_charges": total,
            "contract": contract, "internet_service": internet, "payment_method": payment,
            "gender": gender, "senior_citizen": senior, "partner": partner, "dependents": dependents,
            "phone_service": "Yes", "multiple_lines": "No",
            "online_security": "No", "online_backup": "No",
            "device_protection": "No", "tech_support": "No",
            "streaming_tv": "No", "streaming_movies": "No", "paperless_billing": "Yes",
            "churn": 0,  # placeholder so clean_data doesn't drop row
        }
        input_df = pd.DataFrame([record])
        clean = clean_data(input_df)
        eng   = engineer_features(clean)
        enc   = encode_features(eng)
        X     = enc.drop(columns=["churn"], errors="ignore")
        X     = X.reindex(columns=data["feature_names"], fill_value=0)
        X_sc  = data["scaler"].transform(X.values)

        model = trained[selected_model]
        prob  = model.predict_proba(X_sc)[0][1]

        # Gauge
        color = "#34d399" if prob < 0.4 else ("#fbbf24" if prob < 0.65 else "#f87171")
        fig_g = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 42, "color": color}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40],   "color": "rgba(52,211,153,.15)"},
                    {"range": [40, 65],  "color": "rgba(251,191,36,.15)"},
                    {"range": [65, 100], "color": "rgba(248,113,113,.15)"},
                ],
            },
            title={"text": f"Churn Probability ({selected_model})"},
        ))
        fig_g.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=320)
        st.plotly_chart(fig_g, use_container_width=True)

        risk = "High" if prob >= 0.65 else ("Medium" if prob >= 0.4 else "Low")
        cls  = f"risk-{risk.lower()}"
        if risk == "High":
            st.error(f"⚠️  **High Risk ({prob:.1%})** — This customer is likely to churn. Consider a retention offer.")
        elif risk == "Medium":
            st.warning(f"🟡 **Medium Risk ({prob:.1%})** — Monitor this customer and proactively engage.")
        else:
            st.success(f"✅ **Low Risk ({prob:.1%})** — This customer is likely to stay.")


# ════════════════════════════════════════════════════════════════════════════
# PAGE 4 — Data Explorer
# ════════════════════════════════════════════════════════════════════════════

elif page == "📋 Data Explorer":
    st.subheader("Explore the Dataset")

    col_filter, col_info = st.columns([2, 1])
    with col_filter:
        churn_filter = st.multiselect("Filter by Churn", [0, 1], default=[0, 1])
        contract_filter = st.multiselect("Filter by Contract", df["contract"].unique().tolist(), default=df["contract"].unique().tolist())

    mask = df["churn"].isin(churn_filter) & df["contract"].isin(contract_filter)
    filtered = df[mask]

    with col_info:
        st.metric("Filtered Rows", f"{len(filtered):,}")
        st.metric("Churn Rate", f"{filtered['churn'].mean():.1%}")

    st.dataframe(filtered.head(200), use_container_width=True)

    # Correlation
    st.subheader("Feature Correlations")
    num_cols = ["tenure_months", "monthly_charges", "total_charges", "senior_citizen", "churn"]
    corr = filtered[num_cols].corr()
    fig_corr = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig_corr.update_layout(paper_bgcolor="rgba(0,0,0,0)", font_color="#e8eaf0", height=400)
    st.plotly_chart(fig_corr, use_container_width=True)
