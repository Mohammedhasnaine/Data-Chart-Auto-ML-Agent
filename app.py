import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from groq import Groq
from dotenv import load_dotenv
import os
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              GradientBoostingClassifier, GradientBoostingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, r2_score
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

st.set_page_config(
    page_title="DataChat — AutoML Agent",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { background-color: #0f1117; }
    [data-testid="stSidebar"] {
        background-color: #1a1d27;
        border-right: 1px solid #2d2f3e;
    }
    .main-header {
        background: #1a1d27;
        border: 1px solid #2d2f3e;
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
    }
    .main-header h1 {
        color: #a78bfa;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1rem;
        margin-top: 0.5rem;
        margin-bottom: 0;
    }
    .metric-card {
        background: #1a1d27;
        border: 1px solid #2d2f3e;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card h3 {
        color: #a0aec0;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        margin: 0;
        font-weight: 500;
    }
    .metric-card h2 {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 700;
        margin: 0.4rem 0 0;
    }
    .section-header {
        color: #a78bfa;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 2px;
        margin: 2rem 0 0.8rem;
        font-weight: 600;
        border-bottom: 1px solid #2d2f3e;
        padding-bottom: 0.4rem;
    }
    .chat-message-user {
        background: #1e3a5f;
        border-left: 3px solid #4a9eff;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        color: #e2e8f0;
    }
    .chat-message-ai {
        background: #1e1a2e;
        border-left: 3px solid #a78bfa;
        padding: 1rem 1.2rem;
        border-radius: 8px;
        margin: 0.5rem 0;
        color: #e2e8f0;
    }
    .model-card {
        background: #1a1d27;
        border: 1px solid #2d2f3e;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .model-card h4 {
        color: #a0aec0;
        font-size: 0.78rem;
        margin: 0;
        font-weight: 500;
    }
    .model-card h3 {
        color: #48bb78;
        font-size: 1.5rem;
        font-weight: 700;
        margin: 0.3rem 0 0;
    }
    .best-model {
        border: 1px solid #a78bfa;
        background: #1e1a2e;
    }
    .stButton > button {
        background: #a78bfa !important;
        color: #0f1117 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background: #9061f9 !important;
        color: #ffffff !important;
    }
    [data-testid="stFileUploader"] {
        background-color: #1a1d27;
        border: 1px dashed #a78bfa;
        border-radius: 10px;
        padding: 1rem;
    }
    [data-testid="stFileUploader"] * { color: #e2e8f0 !important; }
    [data-testid="stFileUploader"] button {
        background: #1a1d27 !important;
        border: 1px solid #a78bfa !important;
        color: #a78bfa !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploader"] small { color: #a0aec0 !important; }
    [data-testid="stFileDropzoneInstructions"] * { color: #e2e8f0 !important; }
    [data-testid="stDownloadButton"] > button {
        background: #a78bfa !important;
        color: #0f1117 !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 700 !important;
        width: 100% !important;
    }
    [data-testid="stDownloadButton"] > button:hover {
        background: #9061f9 !important;
        color: #ffffff !important;
    }
    p, li { color: #e2e8f0 !important; }
    label { color: #a0aec0 !important; }
    h1, h2, h3, h4 { color: #ffffff !important; }
    .stDataFrame { border-radius: 8px; }
    div[data-testid="stTextInput"] input {
        background-color: #1a1d27 !important;
        border: 1px solid #2d2f3e !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] { background-color: #1a1d27 !important; }
    div[data-baseweb="select"] * { color: #e2e8f0 !important; }
    div[data-baseweb="select"] > div {
        background-color: #1a1d27 !important;
        border-color: #2d2f3e !important;
    }
    div[data-baseweb="popover"] { background-color: #1a1d27 !important; }
    div[data-baseweb="popover"] * { color: #e2e8f0 !important; }
    div[data-baseweb="menu"] { background-color: #1a1d27 !important; }
    div[data-baseweb="menu"] * { color: #e2e8f0 !important; }
    li[role="option"] {
        background-color: #1a1d27 !important;
        color: #e2e8f0 !important;
    }
    li[role="option"]:hover { background-color: #2d2f3e !important; }
    div[data-testid="stNumberInput"] input {
        background-color: #1a1d27 !important;
        border: 1px solid #2d2f3e !important;
        color: #e2e8f0 !important;
        border-radius: 8px !important;
    }
    div[data-testid="stNumberInput"] button {
        background-color: #2d2f3e !important;
        color: #e2e8f0 !important;
        border: none !important;
    }
    .stSpinner > div { border-top-color: #a78bfa !important; }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📊 DataChat")
    st.markdown(
        "<p style='color:#a0aec0;font-size:0.85rem;margin-top:-0.5rem;'>"
        "AutoML + AI Analysis Agent</p>",
        unsafe_allow_html=True
    )
    st.markdown("---")
    st.markdown(
        "<p style='color:#a78bfa;font-size:0.72rem;text-transform:uppercase;"
        "letter-spacing:1.5px;font-weight:600;'>How it works</p>",
        unsafe_allow_html=True
    )
    steps = [
        "Upload any CSV file",
        "Instant data health report",
        "Auto preprocessing in one click",
        "Trains and compares 3 ML models",
        "Live prediction form",
        "Ask questions in plain English",
        "Download full analysis report",
    ]
    for i, step in enumerate(steps, 1):
        st.markdown(
            f"<p style='color:#e2e8f0;font-size:0.85rem;margin:0.3rem 0;'>"
            f"<span style='color:#a78bfa;font-weight:700;'>{i}.</span> {step}</p>",
            unsafe_allow_html=True
        )
    st.markdown("---")
    st.markdown(
        "<p style='color:#a78bfa;font-size:0.72rem;text-transform:uppercase;"
        "letter-spacing:1.5px;font-weight:600;'>AI Model</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:#48bb78;font-size:0.85rem;margin:0.2rem 0;'>"
        "llama-3.3-70b-versatile</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        "<p style='color:#a0aec0;font-size:0.75rem;'>Powered by Groq</p>",
        unsafe_allow_html=True
    )
    st.markdown("---")
    if st.button("Clear Everything", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 DataChat — AutoML Agent</h1>
    <p>Upload any CSV · Auto preprocessing · Train ML models · Live predictions · Ask in plain English</p>
</div>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
defaults = {
    "chat_history": [],
    "df": None,
    "df_processed": None,
    "models_trained": None,
    "best_model": None,
    "best_model_name": None,
    "best_score": None,
    "target_col": None,
    "problem_type": None,
    "label_encoders": None,
    "scaler": None,
    "feature_cols": None,
    "metric": None,
    "model_results": None,
}
for key, val in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

# ── Helpers ───────────────────────────────────────────────────────────────────

def cl():
    return dict(
        paper_bgcolor="#1a1d27",
        plot_bgcolor="#1a1d27",
        font_color="#e2e8f0",
        title_font_color="#a78bfa",
        title_font_size=14,
        margin=dict(t=50, b=30, l=30, r=30),
    )

def detect_problem_type(df, target_col):
    if df[target_col].dtype == 'object' or df[target_col].nunique() <= 10:
        return "classification"
    return "regression"

def auto_preprocess(df, target_col):
    df_clean = df.copy()
    le_dict = {}
    for col in list(df_clean.columns):
        if col == target_col:
            continue
        if df_clean[col].dtype == 'object' and df_clean[col].nunique() > 50:
            df_clean.drop(columns=[col], inplace=True)
    num_cols = df_clean.select_dtypes(include='number').columns.tolist()
    cat_cols = df_clean.select_dtypes(include='object').columns.tolist()
    if num_cols:
        df_clean[num_cols] = SimpleImputer(strategy='median').fit_transform(df_clean[num_cols])
    if cat_cols:
        df_clean[cat_cols] = SimpleImputer(strategy='most_frequent').fit_transform(df_clean[cat_cols])
    for col in cat_cols:
        le = LabelEncoder()
        df_clean[col] = le.fit_transform(df_clean[col].astype(str))
        le_dict[col] = le
    return df_clean, le_dict

def train_models(df_processed, target_col, problem_type):
    X = df_processed.drop(columns=[target_col])
    y = df_processed[target_col]
    feature_cols = X.columns.tolist()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    if problem_type == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
        }
        metric = "Accuracy"
    else:
        models = {
            "Linear Regression": LinearRegression(),
            "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
        }
        metric = "R² Score"
    results, trained = {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        score = (accuracy_score(y_test, y_pred)
                 if problem_type == "classification"
                 else r2_score(y_test, y_pred))
        results[name] = round(score * 100, 2)
        trained[name] = model
    best_name = max(results, key=results.get)
    return (trained, results, trained[best_name], best_name,
            results[best_name], scaler, feature_cols, metric)

def get_ai_response(question, df, problem_type=None,
                    best_model_name=None, best_score=None, metric=None):
    data_summary = (
        f"Dataset: {df.shape[0]} rows, {df.shape[1]} columns\n"
        f"Columns: {df.columns.tolist()}\n"
        f"Types: {df.dtypes.to_dict()}\n"
        f"Sample:\n{df.head(3).to_string()}\n"
        f"Stats:\n{df.describe().to_string()}"
    )
    model_context = ""
    if best_model_name:
        model_context = (
            f"\nBest trained model: {best_model_name} "
            f"with {metric}: {best_score}%\nProblem type: {problem_type}"
        )
    prompt = (
        "You are a senior data scientist and analyst.\n\n"
        f"Dataset info:\n{data_summary}\n{model_context}\n\n"
        f"Question: {question}\n\n"
        "Give a clear, specific, insightful answer.\n"
        "If a chart would help, suggest one using EXACTLY this format on separate lines:\n"
        "CHART_TYPE: bar/line/pie/scatter\n"
        "X_COLUMN: column_name\n"
        "Y_COLUMN: column_name"
    )
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=1000,
    )
    return response.choices[0].message.content

def parse_ai_response(answer, df):
    lines = answer.split('\n')
    chart_type = x_col = y_col = None
    clean = []
    for line in lines:
        if line.startswith('CHART_TYPE:'):
            chart_type = line.split(':', 1)[1].strip()
        elif line.startswith('X_COLUMN:'):
            x_col = line.split(':', 1)[1].strip()
        elif line.startswith('Y_COLUMN:'):
            y_col = line.split(':', 1)[1].strip()
        else:
            clean.append(line)
    chart_fig = None
    if chart_type and x_col and y_col and x_col in df.columns and y_col in df.columns:
        try:
            color = {"bar": "#a78bfa", "line": "#4a9eff",
                     "scatter": "#48bb78"}.get(chart_type, "#a78bfa")
            if chart_type == 'bar':
                chart_fig = px.bar(df, x=x_col, y=y_col, color_discrete_sequence=[color])
            elif chart_type == 'line':
                chart_fig = px.line(df, x=x_col, y=y_col, color_discrete_sequence=[color])
            elif chart_type == 'pie':
                chart_fig = px.pie(df, names=x_col, values=y_col)
            elif chart_type == 'scatter':
                chart_fig = px.scatter(df, x=x_col, y=y_col, color_discrete_sequence=[color])
            if chart_fig:
                chart_fig.update_layout(**cl())
        except Exception:
            pass
    return '\n'.join(clean).strip(), chart_fig

# ── Main App ──────────────────────────────────────────────────────────────────

uploaded_file = st.file_uploader(
    "Drop your CSV file here — structured or unstructured",
    type=["csv"],
    help="200MB per file • CSV, TSV, TXT",
)

if uploaded_file:
    if st.session_state.df is None:
        try:
            st.session_state.df = pd.read_csv(uploaded_file, encoding='latin1')
        except Exception as e:
            st.error(f"Could not read file: {e}")
            st.stop()

    df = st.session_state.df

    # ── Dataset Overview ──────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Dataset Overview</p>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in zip(
        [c1, c2, c3, c4],
        ["Total Rows", "Total Columns", "Missing Values", "Duplicate Rows"],
        [f"{df.shape[0]:,}", f"{df.shape[1]}",
         f"{df.isnull().sum().sum():,}", f"{df.duplicated().sum():,}"],
    ):
        with col:
            st.markdown(
                f'<div class="metric-card"><h3>{label}</h3><h2>{value}</h2></div>',
                unsafe_allow_html=True
            )

    # ── Data Preview ──────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Data Preview</p>', unsafe_allow_html=True)
    st.dataframe(df.head(10), use_container_width=True)

    # ── Data Health Report ────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Data Health Report</p>', unsafe_allow_html=True)
    hc1, hc2 = st.columns(2)

    with hc1:
        health_rows = []
        for col in df.columns:
            mp = (df[col].isnull().sum() / len(df)) * 100
            status = ("✅ Healthy" if mp == 0
                      else "⚠️ Warning" if mp < 20
                      else "❌ Critical")
            health_rows.append({
                "Column": col,
                "Type": str(df[col].dtype),
                "Unique": df[col].nunique(),
                "Missing %": f"{mp:.1f}%",
                "Status": status,
            })
        st.dataframe(pd.DataFrame(health_rows), use_container_width=True, hide_index=True)

    with hc2:
        numeric_cols = df.select_dtypes(include='number').columns.tolist()
        if len(numeric_cols) >= 2:
            fig = px.imshow(
                df[numeric_cols].corr(),
                color_continuous_scale="RdBu",
                title="Correlation Heatmap",
                aspect="auto",
            )
            fig.update_layout(**cl())
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns for the heatmap.")

    # ── Data Distributions ────────────────────────────────────────────────────
    if numeric_cols:
        st.markdown('<p class="section-header">Data Distributions</p>', unsafe_allow_html=True)
        dist_cols = st.columns(3)
        for i, col in enumerate(numeric_cols[:6]):
            with dist_cols[i % 3]:
                fig = px.histogram(
                    df, x=col, title=col,
                    color_discrete_sequence=["#a78bfa"],
                    marginal="box",
                )
                fig.update_layout(
                    **cl(), showlegend=False,
                    height=280,
                )
                st.plotly_chart(fig, use_container_width=True)

    # ── Quick Visualizations ──────────────────────────────────────────────────
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    if numeric_cols and categorical_cols:
        st.markdown('<p class="section-header">Quick Visualizations</p>', unsafe_allow_html=True)
        vc1, vc2 = st.columns(2)

        with vc1:
            sel_cat = st.selectbox("Category column", categorical_cols, key="cat")
            sel_num = st.selectbox("Numeric column", numeric_cols, key="num")
            grouped = (
                df.groupby(sel_cat)[sel_num]
                .sum().reset_index()
                .sort_values(sel_num, ascending=False).head(10)
            )
            fig = px.bar(
                grouped, x=sel_cat, y=sel_num,
                title=f"Top 10: {sel_num} by {sel_cat}",
                color=sel_num, color_continuous_scale="Viridis",
            )
            fig.update_layout(**cl())
            st.plotly_chart(fig, use_container_width=True)

        with vc2:
            if len(numeric_cols) >= 2:
                x_ax = st.selectbox("X axis", numeric_cols, index=0, key="x")
                y_ax = st.selectbox("Y axis", numeric_cols,
                                    index=min(1, len(numeric_cols) - 1), key="y")
                fig = px.scatter(
                    df, x=x_ax, y=y_ax,
                    title=f"{x_ax} vs {y_ax}",
                    color_discrete_sequence=["#a78bfa"],
                )
                fig.update_layout(**cl())
                st.plotly_chart(fig, use_container_width=True)

    # ── AutoML ────────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">AutoML — Automatic Model Training</p>',
                unsafe_allow_html=True)

    target_col = st.selectbox(
        "Select the column you want to predict (target column)",
        df.columns.tolist(),
        index=len(df.columns) - 1,
        key="target",
    )

    if st.button("Run Auto Preprocessing + Train Models", use_container_width=True):
        with st.spinner("Preprocessing data and training models..."):
            try:
                problem_type = detect_problem_type(df, target_col)
                df_processed, le_dict = auto_preprocess(df, target_col)

                st.write("DEBUG: Preprocessing done")

                (trained, results, best_model, best_name,
                best_score, scaler, feature_cols, metric) = train_models(
                df_processed, target_col, problem_type
                )

                st.write("DEBUG: Training done", results)

                st.session_state.df_processed    = df_processed
                st.session_state.models_trained  = trained
                st.session_state.best_model      = best_model
                st.session_state.best_model_name = best_name
                st.session_state.best_score      = best_score
                st.session_state.target_col      = target_col
                st.session_state.problem_type    = problem_type
                st.session_state.label_encoders  = le_dict
                st.session_state.scaler          = scaler
                st.session_state.feature_cols    = feature_cols
                st.session_state.metric          = metric
                st.session_state.model_results   = results

                st.success("Training complete!")

            except Exception as e:
                st.error(f"Training failed: {e}")
    # ── Model Results ─────────────────────────────────────────────────────────
    if st.session_state.models_trained:
        results   = st.session_state.model_results
        metric    = st.session_state.metric
        best_name = st.session_state.best_model_name

        st.markdown(
            f"<p style='color:#48bb78;font-size:0.9rem;margin-bottom:1rem;'>"
            f"Problem detected: <strong>{st.session_state.problem_type.upper()}</strong>"
            f" &nbsp;·&nbsp; Target: <strong>{st.session_state.target_col}</strong></p>",
            unsafe_allow_html=True,
        )

        # Score cards
        score_cols = st.columns(len(results))
        for col, (name, score) in zip(score_cols, results.items()):
            is_best  = name == best_name
            badge    = ("<br><span style='color:#a78bfa;font-size:0.7rem;font-weight:700;'>"
                        "★ BEST MODEL</span>") if is_best else ""
            card_cls = "model-card best-model" if is_best else "model-card"
            with col:
                st.markdown(
                    f'<div class="{card_cls}">'
                    f'<h4>{name}</h4>'
                    f'<h3>{score}%</h3>'
                    f'<p style="color:#a0aec0;font-size:0.7rem;margin:0;">{metric}{badge}</p>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Model comparison chart
        st.markdown('<p class="section-header">Model Comparison</p>', unsafe_allow_html=True)
        results_df = (
            pd.DataFrame({"Model": list(results.keys()), "Score": list(results.values())})
            .sort_values("Score", ascending=True)
        )
        fig = px.bar(
            results_df, x="Score", y="Model", orientation="h",
            title=f"Model Comparison — {metric}",
            color="Score", color_continuous_scale="Viridis",
            text="Score",
        )
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        min_score = results_df["Score"].min()
        max_score = results_df["Score"].max()

        fig.update_layout(
            **cl(),
            showlegend=False,
            xaxis_range=[min_score - 10, max_score + 10],
            height=280
        )
        st.plotly_chart(fig, use_container_width=True)

        # Feature importance — only for tree based models
        best_model_obj = st.session_state.best_model
        top_feature    = st.session_state.feature_cols[0]  # safe default

        if hasattr(best_model_obj, 'feature_importances_'):
            st.markdown('<p class="section-header">Feature Importance</p>', unsafe_allow_html=True)
            imp_series  = pd.Series(
                best_model_obj.feature_importances_,
                index=st.session_state.feature_cols,
            ).sort_values(ascending=True)
            top_feature = imp_series.idxmax()
            imp_df      = imp_series.tail(10).reset_index()
            imp_df.columns = ["Feature", "Importance"]
            fig = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                title=f"Top Features — {best_name}",
                color="Importance", color_continuous_scale="Viridis",
            )
            fig.update_layout(**cl(), height=320)
            st.plotly_chart(fig, use_container_width=True)

        # Auto generated insights
        st.markdown('<p class="section-header">Auto Generated Insights</p>', unsafe_allow_html=True)
        df_proc  = st.session_state.df_processed
        proc_num = [c for c in df_proc.select_dtypes(include='number').columns
                    if c != st.session_state.target_col]

        ai1, ai2 = st.columns(2)

        with ai1:
            if proc_num:
                fig = px.scatter(
                    df_proc, x=top_feature, y=st.session_state.target_col,
                    title=f"Top feature vs target",
                    color_discrete_sequence=["#a78bfa"],
                )
                fig.update_layout(**cl())
                st.plotly_chart(fig, use_container_width=True)

        with ai2:
            target = st.session_state.target_col
            if st.session_state.problem_type == "classification":
                vc = df_proc[target].value_counts().reset_index()
                vc.columns = [target, "Count"]
                fig = px.pie(
                    vc, names=target, values="Count",
                    title=f"Target class distribution",
                    color_discrete_sequence=px.colors.sequential.Viridis,
                )
            else:
                fig = px.histogram(
                    df_proc, x=target,
                    title=f"Target value distribution",
                    color_discrete_sequence=["#48bb78"],
                    marginal="box",
                )
            fig.update_layout(**cl())
            st.plotly_chart(fig, use_container_width=True)

    # ── Live Prediction Form ──────────────────────────────────────────────────
    if st.session_state.best_model and st.session_state.feature_cols:
        st.markdown('<p class="section-header">Live Prediction</p>', unsafe_allow_html=True)
        st.markdown(
            "<p style='color:#a0aec0;font-size:0.85rem;'>"
            "Adjust the values below and click Predict to get an instant result "
            "from the best trained model.</p>",
            unsafe_allow_html=True,
        )

        feature_cols = st.session_state.feature_cols
        df_processed = st.session_state.df_processed
        input_data   = {}

        form_cols = st.columns(3)
        for i, fcol in enumerate(feature_cols):
            with form_cols[i % 3]:
                col_min  = float(df_processed[fcol].min())
                col_max  = float(df_processed[fcol].max())
                col_mean = float(df_processed[fcol].mean())
                input_data[fcol] = st.number_input(
                    fcol,
                    min_value=col_min,
                    max_value=col_max,
                    value=round(col_mean, 2),
                    key=f"pred_{fcol}",
                )

        if st.button("Predict Now", use_container_width=True):
            try:
                input_df     = pd.DataFrame([input_data])
                input_scaled = st.session_state.scaler.transform(input_df)
                prediction   = st.session_state.best_model.predict(input_scaled)[0]
                pred_display = (round(float(prediction), 2)
                                if st.session_state.problem_type == "regression"
                                else prediction)
                proba = None
                if hasattr(st.session_state.best_model, 'predict_proba'):
                    proba      = st.session_state.best_model.predict_proba(input_scaled)[0]
                    confidence = round(float(max(proba)) * 100, 2)

                pc1, pc2 = st.columns(2)
                with pc1:
                    st.markdown(
                        f'<div class="metric-card">'
                        f'<h3>Prediction — {st.session_state.target_col}</h3>'
                        f'<h2 style="color:#48bb78;">{pred_display}</h2>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                with pc2:
                    if proba is not None:
                        st.markdown(
                            f'<div class="metric-card">'
                            f'<h3>Confidence</h3>'
                            f'<h2 style="color:#a78bfa;">{confidence}%</h2>'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            except Exception as e:
                st.error(f"Prediction failed: {e}")

        # Batch prediction export
        st.markdown('<p class="section-header">Batch Predictions — Export CSV</p>',
                    unsafe_allow_html=True)
        st.markdown(
            "<p style='color:#a0aec0;font-size:0.85rem;'>"
            "Run the trained model on the entire dataset and download predictions.</p>",
            unsafe_allow_html=True,
        )

        if st.button("Generate Predictions for Full Dataset", use_container_width=True):
            with st.spinner("Running predictions..."):
                try:
                    X_all        = st.session_state.df_processed[st.session_state.feature_cols].copy()
                    X_all_scaled = st.session_state.scaler.transform(X_all)
                    all_preds    = st.session_state.best_model.predict(X_all_scaled)
                    df_export    = st.session_state.df_processed.copy()
                    pred_col     = f"Predicted_{st.session_state.target_col}"
                    df_export[pred_col] = (
                        np.round(all_preds.astype(float), 2)
                        if st.session_state.problem_type == "regression"
                        else all_preds
                    )
                    st.markdown(
                        "<p style='color:#a0aec0;font-size:0.85rem;'>Preview — first 10 rows:</p>",
                        unsafe_allow_html=True,
                    )
                    st.dataframe(df_export[[pred_col]].head(10), use_container_width=True)
                    st.download_button(
                        label="Download Predictions CSV",
                        data=df_export.to_csv(index=False),
                        file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
                except Exception as e:
                    st.error(f"Batch prediction failed: {e}")

    # ── AI Chat ───────────────────────────────────────────────────────────────
    st.markdown('<p class="section-header">Ask Your Data</p>', unsafe_allow_html=True)

    for chat in st.session_state.chat_history:
        st.markdown(
            f'<div class="chat-message-user">'
            f'<strong style="color:#4a9eff;">You</strong><br>{chat["question"]}'
            f'</div>'
            f'<div class="chat-message-ai">'
            f'<strong style="color:#a78bfa;">AI</strong><br>{chat["answer"]}'
            f'</div>',
            unsafe_allow_html=True,
        )
        if chat.get("chart"):
            st.plotly_chart(chat["chart"], use_container_width=True)

    qc, bc = st.columns([5, 1])
    with qc:
        user_question = st.text_input(
            "question",
            placeholder="e.g. Which feature impacts the prediction most?",
            label_visibility="collapsed",
        )
    with bc:
        ask_btn = st.button("Ask ↗", use_container_width=True)

    if ask_btn and user_question:
        with st.spinner("Thinking..."):
            try:
                raw_answer = get_ai_response(
                    user_question, df,
                    st.session_state.problem_type,
                    st.session_state.best_model_name,
                    st.session_state.best_score,
                    st.session_state.metric,
                )
                final_answer, chart_fig = parse_ai_response(raw_answer, df)
                st.session_state.chat_history.append({
                    "question": user_question,
                    "answer":   final_answer,
                    "chart":    chart_fig,
                    "time":     datetime.now().strftime("%H:%M"),
                })
                st.rerun()
            except Exception as e:
                st.error(f"AI response failed: {e}")

    if st.session_state.chat_history:
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    # ── Export Full Report ────────────────────────────────────────────────────
    if st.session_state.chat_history or st.session_state.best_model_name:
        st.markdown('<p class="section-header">Export Full Report</p>', unsafe_allow_html=True)
        report  = f"DataChat AutoML Report\nGenerated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n\n"
        report += f"Dataset: {uploaded_file.name}\n"
        report += f"Rows: {df.shape[0]:,}  |  Columns: {df.shape[1]}\n\n"
        if st.session_state.best_model_name:
            report += "=" * 50 + "\nAUTOML RESULTS\n" + "=" * 50 + "\n"
            report += f"Problem Type : {st.session_state.problem_type}\n"
            report += f"Target Column: {st.session_state.target_col}\n"
            report += f"Best Model   : {st.session_state.best_model_name}\n"
            report += f"Best Score   : {st.session_state.best_score}%\n\nAll Model Scores:\n"
            for name, score in st.session_state.model_results.items():
                marker = " <- BEST" if name == st.session_state.best_model_name else ""
                report += f"  {name}: {score}%{marker}\n"
        if st.session_state.chat_history:
            report += "\n" + "=" * 50 + "\nCONVERSATION HISTORY\n" + "=" * 50 + "\n\n"
            for i, chat in enumerate(st.session_state.chat_history, 1):
                report += f"Q{i}: {chat['question']}\nA{i}: {chat['answer']}\n\n"
        st.download_button(
            label="Download Full Report",
            data=report,
            file_name=f"datachat_report_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime="text/plain",
            use_container_width=True,
        )

else:
    st.markdown("""
    <div style="text-align:center;padding:4rem 2rem;">
        <h2 style="color:#a78bfa;font-size:1.8rem;">Upload a CSV to begin</h2>
        <p style="color:#a0aec0;font-size:1rem;">
            Supports structured tables, key-value pairs, logs, and messy files<br>
            — comma, tab, or pipe-separated, up to 200 MB
        </p>
    </div>
    """, unsafe_allow_html=True)