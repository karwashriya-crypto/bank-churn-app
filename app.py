"""
================================================================================
 BANK CUSTOMER CHURN — PREDICTIVE MODELING & RISK SCORING
 One-file deliverable: EDA, feature engineering, model training & evaluation,
 SHAP explainability, an interactive risk calculator / what-if simulator,
 the research paper narrative, and the executive summary — all in this file.
================================================================================
 Run with:  streamlit run app.py
 Requires:  European_Bank.csv in the same folder as this script
            pip install -r requirements.txt
================================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, roc_curve, confusion_matrix)
import xgboost as xgb
import shap

st.set_page_config(page_title="Bank Churn Risk Scoring", page_icon="🏦", layout="wide")

DATA_PATH = "European_Bank.csv"

# ==============================================================================
# 1. DATA LOADING, EDA STATS, PREPROCESSING & FEATURE ENGINEERING  (cached)
# ==============================================================================
@st.cache_data
def load_and_prepare():
    raw = pd.read_csv(DATA_PATH)

    eda = {
        "n_rows": raw.shape[0],
        "n_cols": raw.shape[1],
        "missing_total": int(raw.isnull().sum().sum()),
        "duplicate_ids": int(raw["CustomerId"].duplicated().sum()),
        "churn_rate": float(raw["Exited"].mean()),
        "churn_by_geo": raw.groupby("Geography")["Exited"].mean().round(4),
        "churn_by_gender": raw.groupby("Gender")["Exited"].mean().round(4),
        "churn_by_products": raw.groupby("NumOfProducts")["Exited"].mean().round(4),
        "churn_by_active": raw.groupby("IsActiveMember")["Exited"].mean().round(4),
        "numeric_describe": raw[["CreditScore", "Age", "Tenure", "Balance", "EstimatedSalary"]].describe(),
    }

    # ---- Preprocessing ----
    data = raw.drop(columns=["CustomerId", "Surname", "Year"])
    data = pd.get_dummies(data, columns=["Geography", "Gender"], drop_first=True)

    # ---- Feature engineering ----
    data["BalanceSalaryRatio"] = data["Balance"] / (data["EstimatedSalary"] + 1)
    data["ProductDensity"] = data["NumOfProducts"] / (data["Tenure"] + 1)
    data["EngagementProductInteraction"] = data["IsActiveMember"] * data["NumOfProducts"]
    data["AgeTenureInteraction"] = data["Age"] * data["Tenure"]
    data["IsZeroBalance"] = (data["Balance"] == 0).astype(int)

    return raw, data, eda


# ==============================================================================
# 2. MODEL DEVELOPMENT & EVALUATION  (cached — trains once per session)
# ==============================================================================
@st.cache_resource
def train_models(data: pd.DataFrame):
    X = data.drop(columns=["Exited"])
    y = data["Exited"]
    feature_names = X.columns.tolist()

    # Stratified train-test split, preserving churn class distribution
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
        "XGBoost": xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                       eval_metric="logloss", random_state=42),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results, fitted, roc_curves = {}, {}, {}

    for name, model in models.items():
        Xtr, Xte = (X_train_scaled, X_test_scaled) if name == "Logistic Regression" else (X_train, X_test)
        model.fit(Xtr, y_train)
        fitted[name] = model

        y_pred = model.predict(Xte)
        y_proba = model.predict_proba(Xte)[:, 1]
        cv_scores = cross_val_score(model, Xtr, y_train, cv=skf, scoring="roc_auc")

        results[name] = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_proba),
            "cv_roc_auc_mean": cv_scores.mean(),
            "cv_roc_auc_std": cv_scores.std(),
            "confusion_matrix": confusion_matrix(y_test, y_pred),
        }
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        roc_curves[name] = (fpr, tpr)

    best_name = max(results, key=lambda k: results[k]["roc_auc"])

    # Feature importance from the best tree-based model (fallback to Random Forest)
    imp_model_name = best_name if best_name != "Logistic Regression" else "Random Forest"
    imp_model = fitted[imp_model_name]
    importances = (imp_model.feature_importances_ if hasattr(imp_model, "feature_importances_")
                   else np.abs(imp_model.coef_[0]))
    feat_imp = pd.DataFrame({"feature": feature_names, "importance": importances}) \
        .sort_values("importance", ascending=False).reset_index(drop=True)

    defaults = X.median(numeric_only=True).to_dict()

    return {
        "feature_names": feature_names, "scaler": scaler, "fitted": fitted,
        "results": results, "roc_curves": roc_curves, "best_name": best_name,
        "imp_model_name": imp_model_name, "feat_imp": feat_imp, "defaults": defaults,
        "X_test": X_test, "y_test": y_test, "X": X, "y": y,
    }


# ==============================================================================
# 3. MODEL EXPLAINABILITY — SHAP  (cached)
# ==============================================================================
@st.cache_resource
def compute_shap(_fitted_best_model, _X, best_name, imp_model_name, sample_n=1000):
    model_for_shap = _fitted_best_model if best_name != "Logistic Regression" else None
    if model_for_shap is None:
        return None  # Skip SHAP for a plain logistic regression edge case
    X_sample = _X.sample(min(sample_n, len(_X)), random_state=42)
    explainer = shap.TreeExplainer(model_for_shap)
    shap_values = explainer.shap_values(X_sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    mean_abs = np.abs(shap_values).mean(axis=0)
    shap_imp = pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": mean_abs}) \
        .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    return {"shap_values": shap_values, "X_sample": X_sample, "shap_imp": shap_imp}


# ==============================================================================
# 4. HELPERS FOR THE INTERACTIVE PAGES
# ==============================================================================
def build_feature_row(inputs: dict, feature_names, defaults) -> pd.DataFrame:
    row = defaults.copy()
    row.update(inputs)
    balance, salary, tenure = row["Balance"], row["EstimatedSalary"], row["Tenure"]
    num_products, active, age = row["NumOfProducts"], row["IsActiveMember"], row["Age"]
    row["BalanceSalaryRatio"] = balance / (salary + 1)
    row["ProductDensity"] = num_products / (tenure + 1)
    row["EngagementProductInteraction"] = active * num_products
    row["AgeTenureInteraction"] = age * tenure
    row["IsZeroBalance"] = 1 if balance == 0 else 0
    return pd.DataFrame([row])[feature_names]


def predict_proba(model_name, X_row, fitted, scaler):
    model = fitted[model_name]
    X_in = scaler.transform(X_row) if model_name == "Logistic Regression" else X_row
    return float(model.predict_proba(X_in)[0, 1])


def risk_band(prob):
    if prob < 0.30:
        return "Low", "#2E86AB"
    elif prob < 0.60:
        return "Medium", "#E9C46A"
    return "High", "#E63946"


# ==============================================================================
# RUN THE PIPELINE (once, cached)
# ==============================================================================
raw_df, processed_df, eda = load_and_prepare()
M = train_models(processed_df)
S = compute_shap(M["fitted"][M["best_name"]], M["X"], M["best_name"], M["imp_model_name"])

BEST = M["best_name"]
best_metrics = M["results"][BEST]

# ==============================================================================
# SIDEBAR NAVIGATION
# ==============================================================================
st.sidebar.title("🏦 Churn Risk Suite")
page = st.sidebar.radio("Navigate", [
    "📝 Executive Summary",
    "📘 Project Brief",
    "📊 Exploratory Data Analysis",
    "🤖 Model Performance",
    "🔍 Explainability",
    "🧮 Churn Risk Calculator",
    "🔁 What-If Simulator",
    "📈 Probability Distribution",
])
st.sidebar.markdown("---")
st.sidebar.caption(f"Best model: **{BEST}**")
st.sidebar.caption(f"Test ROC-AUC: **{best_metrics['roc_auc']:.3f}**")
st.sidebar.caption(f"Churn rate in data: **{eda['churn_rate']*100:.1f}%**")

GEOGRAPHIES, GENDERS = ["France", "Germany", "Spain"], ["Female", "Male"]

# ==============================================================================
# PAGE: EXECUTIVE SUMMARY
# ==============================================================================
if page == "📝 Executive Summary":
    st.title("Executive Summary")
    st.caption("Predictive Modeling and Risk Scoring for Bank Customer Churn")

    top3 = M["feat_imp"].head(3)["feature"].tolist()
    st.markdown(f"""
Customer churn currently sits at **{eda['churn_rate']*100:.1f}%** across
**{eda['n_rows']:,}** customers in this dataset, directly affecting customer lifetime
value, revenue stability, and cross-sell potential. This project replaces the bank's
reactive, broad-brush retention approach with a **predictive churn intelligence system**
that scores every customer's probability of leaving *before* they leave.

**What was built.** Five candidate models were trained and compared — Logistic
Regression as an interpretability benchmark, Decision Tree, Random Forest, Gradient
Boosting, and XGBoost. The best performer, **{BEST}**, reaches **{best_metrics['roc_auc']*100:.1f}%
ROC-AUC** and **{best_metrics['accuracy']*100:.1f}% accuracy** on held-out test data
(5-fold cross-validated AUC: {best_metrics['cv_roc_auc_mean']*100:.1f}% ± {best_metrics['cv_roc_auc_std']*100:.1f}).

**What drives churn.** The strongest predictors are **{top3[0]}**, **{top3[1]}**, and
**{top3[2]}**. In plain terms: customers holding 3–4 products churn at dramatically
higher rates than expected, inactive customers churn roughly {eda['churn_by_active'][0]/eda['churn_by_active'][1]:.1f}×
as often as active ones, and German customers churn at nearly double the rate of
French or Spanish customers.

**Recommendation.** Deploy probability-based risk scoring (via the calculator and
what-if simulator in this tool) to target retention spend at the medium-and-high-risk
segments rather than the full customer base — reducing wasted outreach while catching
more at-risk customers earlier.
""")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers Analyzed", f"{eda['n_rows']:,}")
    c2.metric("Overall Churn Rate", f"{eda['churn_rate']*100:.1f}%")
    c3.metric("Best Model", BEST)
    c4.metric("Model ROC-AUC", f"{best_metrics['roc_auc']*100:.1f}%")

    st.info("Use the sidebar to explore the full research paper, live EDA, model "
            "comparisons, SHAP-based explainability, and the interactive risk tools.")

# ==============================================================================
# PAGE: PROJECT BRIEF  (Background, Problem Statement, Objectives, Dataset, Methodology)
# ==============================================================================
elif page == "📘 Project Brief":
    st.title("Predictive Modeling and Risk Scoring for Bank Customer Churn")
    st.caption("Research paper — background, problem statement, objectives, and methodology")

    st.header("Background and Context")
    st.write("""
Customer churn directly impacts customer lifetime value (CLV), revenue stability,
cross-sell and upsell potential, and the long-term competitiveness of retail banks.
Traditional churn analysis explains *why* churn happened after the fact; modern
banking requires early identification of customers who are *likely* to churn, enabling
proactive retention campaigns, personalized offers, and targeted customer engagement.
This project introduces a predictive churn intelligence system that assigns risk
probabilities to customers before they leave.
""")

    st.header("Problem Statement")
    st.write("""
Despite having rich customer-level data, banks often lack accurate churn prediction
models, quantitative churn risk scores, and explainable insights into churn drivers.
As a result, retention actions tend to be reactive rather than proactive, broad rather
than targeted, and inefficient and costly.
""")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Primary Objectives")
        st.markdown("- Predict customer churn with high accuracy\n"
                     "- Generate churn probability scores\n"
                     "- Identify key churn drivers")
    with c2:
        st.subheader("Secondary Objectives")
        st.markdown("- Reduce false positives in churn detection\n"
                     "- Improve interpretability of ML models\n"
                     "- Enable scenario-based churn risk analysis")

    st.header("Dataset Description")
    st.dataframe(pd.DataFrame({
        "Column": ["CustomerId", "Surname", "CreditScore", "Geography", "Gender", "Age",
                   "Tenure", "Balance", "NumOfProducts", "HasCrCard", "IsActiveMember",
                   "EstimatedSalary", "Exited"],
        "Description": ["Unique customer identifier", "Customer surname", "Customer creditworthiness",
                         "France, Spain, Germany", "Male / Female", "Customer age", "Years with the bank",
                         "Account balance", "Number of bank products", "Credit card ownership",
                         "Activity indicator", "Estimated annual salary", "Churn indicator (target)"]
    }), use_container_width=True, hide_index=True)
    st.caption(f"{eda['n_rows']:,} rows · {eda['missing_total']} missing values · "
               f"{eda['duplicate_ids']} duplicate customer IDs")

    st.header("Analytical Methodology (Step-by-Step)")
    st.markdown("""
**1. Data Preprocessing** — dropped non-informative identifiers (`CustomerId`, `Surname`);
one-hot encoded `Geography` and `Gender`; scaled numeric features for the logistic
regression baseline.

**2. Feature Engineering** — derived `BalanceSalaryRatio`, `ProductDensity`,
`EngagementProductInteraction` (activity × products held), `AgeTenureInteraction`, and
an `IsZeroBalance` flag.

**3. Train–Test Strategy** — stratified 80/20 split preserving the churn class
distribution, plus 5-fold stratified cross-validation on the training set.

**4. Model Development** — Logistic Regression (interpretability benchmark), Decision
Tree, Random Forest, Gradient Boosting, and XGBoost.

**5. Model Evaluation** — Accuracy, Precision, Recall, F1-score, and ROC-AUC (see
*Model Performance* page).

**6. Model Explainability** — feature importance ranking and SHAP value analysis (see
*Explainability* page), critical for regulatory compliance and business trust.
""")

    st.header("Predictive Target Definition")
    st.markdown("- **Target variable:** `Exited` (1 = customer churned, 0 = customer retained)\n"
                 "- **Prediction output:** churn probability (0–1) and a binary churn flag (threshold-based)")

# ==============================================================================
# PAGE: EXPLORATORY DATA ANALYSIS
# ==============================================================================
elif page == "📊 Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{eda['n_rows']:,}")
    c2.metric("Missing Values", eda["missing_total"])
    c3.metric("Duplicate IDs", eda["duplicate_ids"])
    c4.metric("Churn Rate", f"{eda['churn_rate']*100:.2f}%")

    st.markdown("---")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig = px.bar(x=["Retained (0)", "Churned (1)"],
                      y=[eda["churn_rate"]*0+ (1-eda['churn_rate']), eda['churn_rate']],
                      labels={"x": "", "y": "Proportion"}, color=["Retained", "Churned"],
                      color_discrete_map={"Retained": "#2E86AB", "Churned": "#E63946"},
                      title="Churn Distribution")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with r1c2:
        fig = px.bar(eda["churn_by_geo"], labels={"value": "Churn Rate", "Geography": "Geography"},
                      title="Churn Rate by Geography", color=eda["churn_by_geo"].index)
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig = px.box(raw_df, x="Exited", y="Age", color="Exited",
                      color_discrete_map={0: "#2E86AB", 1: "#E63946"}, title="Age Distribution by Churn")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
    with r2c2:
        fig = px.bar(eda["churn_by_products"], labels={"value": "Churn Rate", "NumOfProducts": "# Products"},
                      title="Churn Rate by Number of Products")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fig = px.bar(eda["churn_by_active"], labels={"value": "Churn Rate", "IsActiveMember": "Active?"},
                      title="Churn Rate: Active vs Inactive")
        fig.update_layout(showlegend=False, height=350, xaxis=dict(tickvals=[0, 1], ticktext=["Inactive", "Active"]))
        st.plotly_chart(fig, use_container_width=True)
    with r3c2:
        fig = px.box(raw_df, x="Exited", y="Balance", color="Exited",
                      color_discrete_map={0: "#2E86AB", 1: "#E63946"}, title="Balance Distribution by Churn")
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("Correlation Matrix")
    num_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "HasCrCard",
                "IsActiveMember", "EstimatedSalary", "Exited"]
    corr = raw_df[num_cols].corr()
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig.update_layout(height=500)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Key Findings")
    st.markdown(f"""
- Churn is **imbalanced**: {eda['churn_rate']*100:.1f}% churned vs {(1-eda['churn_rate'])*100:.1f}% retained —
  models are evaluated with precision/recall/ROC-AUC, not accuracy alone.
- **Germany** shows the highest churn rate ({eda['churn_by_geo']['Germany']*100:.1f}%), roughly double
  France ({eda['churn_by_geo']['France']*100:.1f}%) and Spain ({eda['churn_by_geo']['Spain']*100:.1f}%).
- **Inactive members** churn at {eda['churn_by_active'][0]*100:.1f}% vs {eda['churn_by_active'][1]*100:.1f}%
  for active members — engagement is protective.
- Customers with **3–4 products** churn far more than those with 1–2 — likely a sign of
  over-selling or an unresolved service issue rather than loyalty.
""")

# ==============================================================================
# PAGE: MODEL PERFORMANCE
# ==============================================================================
elif page == "🤖 Model Performance":
    st.title("Model Development & Evaluation")

    rows = []
    for name, r in M["results"].items():
        rows.append({"Model": name, "Accuracy": r["accuracy"], "Precision": r["precision"],
                      "Recall": r["recall"], "F1-Score": r["f1_score"], "ROC-AUC": r["roc_auc"],
                      "CV ROC-AUC (mean±std)": f"{r['cv_roc_auc_mean']:.3f} ± {r['cv_roc_auc_std']:.3f}"})
    results_df = pd.DataFrame(rows).set_index("Model")
    st.dataframe(results_df.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}",
                                            "F1-Score": "{:.3f}", "ROC-AUC": "{:.3f}"})
                 .highlight_max(subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                                 color="#d4edda"),
                 use_container_width=True)

    metric_choice = st.selectbox("Compare metric across models",
                                  ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"])
    fig = px.bar(results_df.reset_index(), x="Model", y=metric_choice, color="Model", text_auto=".3f")
    fig.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("ROC Curves — All Models")
    fig = go.Figure()
    for name, (fpr, tpr) in M["roc_curves"].items():
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                   name=f"{name} (AUC={M['results'][name]['roc_auc']:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"),
                               showlegend=False))
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader(f"Confusion Matrix — Best Model ({BEST})")
    cm = M["results"][BEST]["confusion_matrix"]
    fig_cm = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                         labels=dict(x="Predicted", y="Actual", color="Count"),
                         x=["Retained", "Churned"], y=["Retained", "Churned"])
    fig_cm.update_layout(height=400)
    st.plotly_chart(fig_cm, use_container_width=True)

    st.caption("**Metric guide:** Accuracy = overall correctness · Precision = control false churn "
               "alarms · Recall = capture actual churners · F1 = balance of precision & recall · "
               "ROC-AUC = overall model discrimination ability.")

# ==============================================================================
# PAGE: EXPLAINABILITY
# ==============================================================================
elif page == "🔍 Explainability":
    st.title("Model Explainability")
    st.caption(f"What drives churn predictions in the {BEST} model")

    st.subheader("Feature Importance")
    top_n = st.slider("Number of features to show", 5, len(M["feat_imp"]), 10)
    top_feats = M["feat_imp"].head(top_n)
    fig = px.bar(top_feats.sort_values("importance"), x="importance", y="feature", orientation="h",
                  color="importance", color_continuous_scale="Blues")
    fig.update_layout(height=450, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    if S is not None:
        st.subheader("SHAP Value Analysis")
        shap_top = S["shap_imp"].head(top_n)
        fig2 = px.bar(shap_top.sort_values("mean_abs_shap"), x="mean_abs_shap", y="feature",
                       orientation="h", color="mean_abs_shap", color_continuous_scale="Purples",
                       labels={"mean_abs_shap": "Mean |SHAP value|"})
        fig2.update_layout(height=450, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("Higher mean |SHAP value| = larger average impact (positive or negative) on the "
                   "predicted churn probability across customers.")
        st.dataframe(shap_top, use_container_width=True, hide_index=True)
    else:
        st.info("SHAP analysis applies to the tree-based best model.")

    st.subheader("Business Insights & Recommendations")
    top3 = M["feat_imp"].head(3)["feature"].tolist()
    st.markdown(f"""
- **{top3[0]}, {top3[1]}, {top3[2]}** are the leading churn drivers — retention efforts
  should prioritize customers who are inactive, hold multiple products, or fall in
  higher-risk age bands.
- Customers with **3–4 products** and **low activity** form a distinct high-risk cluster —
  worth investigating for product-fit or service friction issues, not just loyalty offers.
- **Explainability is critical for regulatory compliance and business trust** — SHAP
  values let the bank justify individual risk scores to auditors and to customers.
""")

# ==============================================================================
# PAGE: CHURN RISK CALCULATOR
# ==============================================================================
elif page == "🧮 Churn Risk Calculator":
    st.title("Customer Churn Risk Calculator")
    st.caption("Enter a customer's profile to get a churn probability and risk band.")

    col1, col2, col3 = st.columns(3)
    with col1:
        credit_score = st.slider("Credit Score", 300, 900, 650)
        age = st.slider("Age", 18, 92, 38)
        tenure = st.slider("Tenure (years with bank)", 0, 10, 5)
        geography = st.selectbox("Geography", GEOGRAPHIES)
    with col2:
        balance = st.number_input("Account Balance (€)", 0.0, 300000.0, 75000.0, step=1000.0)
        salary = st.number_input("Estimated Salary (€)", 0.0, 300000.0, 100000.0, step=1000.0)
        gender = st.selectbox("Gender", GENDERS)
    with col3:
        num_products = st.slider("Number of Products", 1, 4, 2)
        has_card = st.radio("Has Credit Card?", ["Yes", "No"], horizontal=True)
        is_active = st.radio("Active Member?", ["Yes", "No"], horizontal=True)

    inputs = {
        "CreditScore": credit_score, "Age": age, "Tenure": tenure, "Balance": balance,
        "NumOfProducts": num_products, "HasCrCard": 1 if has_card == "Yes" else 0,
        "IsActiveMember": 1 if is_active == "Yes" else 0, "EstimatedSalary": salary,
        "Geography_Germany": 1 if geography == "Germany" else 0,
        "Geography_Spain": 1 if geography == "Spain" else 0,
        "Gender_Male": 1 if gender == "Male" else 0,
    }
    X_row = build_feature_row(inputs, M["feature_names"], M["defaults"])
    prob = predict_proba(BEST, X_row, M["fitted"], M["scaler"])
    band, color = risk_band(prob)

    st.markdown("---")
    c1, c2 = st.columns([1, 2])
    with c1:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=prob * 100, number={"suffix": "%"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color},
                   "steps": [{"range": [0, 30], "color": "#e8f4f8"},
                             {"range": [30, 60], "color": "#fdf0d5"},
                             {"range": [60, 100], "color": "#fbe4e6"}]},
            title={"text": "Churn Probability"}))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        st.metric("Risk Band", band)
        st.write(f"**Model:** {BEST}")
        if band == "High":
            st.error("High churn risk. Recommend proactive retention outreach.")
        elif band == "Medium":
            st.warning("Moderate churn risk. Consider a targeted engagement offer.")
        else:
            st.success("Low churn risk. No immediate action needed.")

# ==============================================================================
# PAGE: WHAT-IF SIMULATOR
# ==============================================================================
elif page == "🔁 What-If Simulator":
    st.title("What-If Scenario Simulator")
    st.caption("Adjust engagement and product variables to see how churn probability shifts.")

    base_col, sim_col = st.columns(2)
    with base_col:
        st.subheader("Baseline Customer")
        age_b = st.slider("Age", 18, 92, 45, key="age_b")
        tenure_b = st.slider("Tenure", 0, 10, 3, key="tenure_b")
        balance_b = st.number_input("Balance (€)", 0.0, 300000.0, 50000.0, step=1000.0, key="bal_b")
        products_b = st.slider("Number of Products", 1, 4, 1, key="prod_b")
        active_b = st.radio("Active Member?", ["Yes", "No"], index=1, horizontal=True, key="act_b")

    base_inputs = {"CreditScore": 650, "Age": age_b, "Tenure": tenure_b, "Balance": balance_b,
                    "NumOfProducts": products_b, "HasCrCard": 1,
                    "IsActiveMember": 1 if active_b == "Yes" else 0, "EstimatedSalary": 100000.0,
                    "Geography_Germany": 0, "Geography_Spain": 0, "Gender_Male": 0}
    base_prob = predict_proba(BEST, build_feature_row(base_inputs, M["feature_names"], M["defaults"]),
                               M["fitted"], M["scaler"])

    with sim_col:
        st.subheader("Simulated Change")
        st.write("Modify **engagement / product** variables only:")
        products_s = st.slider("New Number of Products", 1, 4, min(products_b + 1, 4), key="prod_s")
        active_s = st.radio("New Active Status", ["Yes", "No"], index=0, horizontal=True, key="act_s")

    sim_inputs = base_inputs.copy()
    sim_inputs["NumOfProducts"] = products_s
    sim_inputs["IsActiveMember"] = 1 if active_s == "Yes" else 0
    sim_prob = predict_proba(BEST, build_feature_row(sim_inputs, M["feature_names"], M["defaults"]),
                              M["fitted"], M["scaler"])

    st.markdown("---")
    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline Churn Probability", f"{base_prob*100:.1f}%")
    m2.metric("Simulated Churn Probability", f"{sim_prob*100:.1f}%",
              delta=f"{(sim_prob-base_prob)*100:+.1f} pp", delta_color="inverse")
    m3.metric("Risk Reduction" if sim_prob < base_prob else "Risk Increase",
              f"{abs(sim_prob-base_prob)*100:.1f} pp")

    fig = go.Figure(go.Bar(x=["Baseline", "Simulated"], y=[base_prob*100, sim_prob*100],
                             marker_color=["#94A3B8", "#2E86AB"],
                             text=[f"{base_prob*100:.1f}%", f"{sim_prob*100:.1f}%"], textposition="outside"))
    fig.update_layout(yaxis_title="Churn Probability (%)", height=350, showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

# ==============================================================================
# PAGE: PROBABILITY DISTRIBUTION
# ==============================================================================
elif page == "📈 Probability Distribution":
    st.title("Churn Probability Distribution")
    st.caption("Distribution of predicted churn probabilities across the customer base.")

    X_all = M["X"]
    X_in = M["scaler"].transform(X_all) if BEST == "Logistic Regression" else X_all
    all_probs = M["fitted"][BEST].predict_proba(X_in)[:, 1]
    dist_df = pd.DataFrame({"probability": all_probs, "actual": M["y"].map({0: "Retained", 1: "Churned"})})

    fig = px.histogram(dist_df, x="probability", color="actual", nbins=40, barmode="overlay", opacity=0.7,
                         color_discrete_map={"Retained": "#2E86AB", "Churned": "#E63946"},
                         labels={"probability": "Predicted Churn Probability"})
    fig.update_layout(height=450)
    st.plotly_chart(fig, use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Low Risk (<30%)", f"{(all_probs < 0.30).sum():,}")
    c2.metric("Medium Risk (30–60%)", f"{((all_probs >= 0.30) & (all_probs < 0.60)).sum():,}")
    c3.metric("High Risk (≥60%)", f"{(all_probs >= 0.60).sum():,}")
