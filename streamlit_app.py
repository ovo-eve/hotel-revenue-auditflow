import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import streamlit.components.v1 as components
from io import BytesIO
import html

# ==========================================
# 0. 页面配置与 CSS 样式 
# ==========================================
st.set_page_config(
    page_title="Hotel Revenue Fraud Detection",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="collapsed",
)

def load_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
        :root { --ink:#18323b; --muted:#687b80; --cream:#f6f1e8; --paper:#fffdf8;
                --stone:#e9dfcf; --teal:#167c78; --teal2:#66b9ac; --red:#d85850;
                --gold:#bd8c42; --line:#d9cebd; }
        html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
        .stApp { background:radial-gradient(circle at 85% 0%,#e5f1ed 0,transparent 30%),
                 linear-gradient(180deg,#fbf8f1 0%,#f3eee5 100%); }
        header[data-testid="stHeader"] { background:transparent; }
        #MainMenu, footer { visibility:hidden; }
        .block-container { max-width:1380px; padding-top:1.4rem; padding-bottom:4rem; }
        .topbar { display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line);
                  padding:0 0 14px; margin-bottom:22px; }
        .topbar .name { font-size:13px; letter-spacing:.16em; font-weight:700; }
        .topbar .status { color:var(--teal); font-size:12px; font-weight:700; }
        .hero-kicker { color:var(--teal); letter-spacing:.16em; font-size:12px; font-weight:700; margin-bottom:8px; }
        .hero-title { font-family:'Playfair Display',serif; font-size:clamp(40px,5.5vw,76px); line-height:.98;
                      max-width:860px; margin:0; color:#17343d; letter-spacing:-.035em; }
        .hero-copy { color:var(--muted); max-width:720px; font-size:16px; line-height:1.65; margin:18px 0 24px; }
        .section-title { font-family:'Playfair Display',serif; font-size:31px; margin:0 0 6px; }
        .section-copy { color:var(--muted); margin:0 0 18px; font-size:14px; }
        [data-testid="stFileUploader"] { border:1px dashed #a9bcb7; border-radius:16px; padding:8px;
                                         background:rgba(255,253,248,.75); }
        .stButton > button, .stDownloadButton > button { border-radius:999px; min-height:44px; font-weight:700;
          border:1px solid #1a6f6d; color:#176b69; background:#fafffc; }
        .stButton > button[kind="primary"] { background:#176f6c; color:white; border-color:#176f6c; }
        .stButton > button:hover, .stDownloadButton > button:hover { border-color:#bd8c42; color:#8b632d; }
        [data-testid="stMetric"] { background:rgba(255,253,248,.86); border:1px solid var(--line);
                                  border-radius:16px; padding:18px 20px; min-height:120px; }
        [data-testid="stMetricLabel"] { color:var(--muted); }
        [data-testid="stMetricValue"] { color:var(--ink); font-family:'Playfair Display',serif; }
        .model-note { background:#edf6f2; border-left:4px solid var(--teal); border-radius:10px;
                      padding:14px 16px; color:#38585c; font-size:13px; line-height:1.55; }
        .risk-legend { display:flex; gap:18px; flex-wrap:wrap; color:var(--muted); font-size:12px; margin:8px 0 16px; }
        .risk-legend i { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
        .table-title { font-weight:700; margin:18px 0 8px; }
        div[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:12px; overflow:hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 1. 核心算法逻辑 
# ==========================================
class DataValidationError(ValueError):
    pass

class ExpectedRevenueModel:
    def __init__(self, coefficients, hotel_levels):
        self.coefficients = coefficients
        self.hotel_levels = hotel_levels

    def _design_matrix(self, data: pd.DataFrame) -> np.ndarray:
        numeric = data[["price", "seasonality", "market_trend", "competitor_price"]].to_numpy(dtype=float)
        dummies = np.column_stack([
            (data["hotel_id"].astype(str).to_numpy() == level).astype(float)
            for level in self.hotel_levels[1:]
        ]) if len(self.hotel_levels) > 1 else np.empty((len(data), 0))
        return np.column_stack([np.ones(len(data)), numeric, dummies])

    def predict(self, data: pd.DataFrame) -> pd.Series:
        matrix = self._design_matrix(data)
        return pd.Series(matrix @ self.coefficients, index=data.index)

def simulate_hotel_data(n_hotels=4, n_days=90, seed=100):
    rng = np.random.default_rng(seed)
    hotel_ids = np.arange(n_hotels)
    days = np.arange(n_days)
    data = pd.MultiIndex.from_product([hotel_ids, days], names=["hotel_id", "day"]).to_frame(index=False)
    
    hotel_quality = rng.normal(0, 1, size=n_hotels)
    data["hotel_quality"] = data["hotel_id"].map(dict(zip(hotel_ids, hotel_quality)))
    data["seasonality"] = 0.35 * np.sin(2 * np.pi * data["day"] / 365) + 0.15 * np.sin(2 * np.pi * data["day"] / 7) + rng.normal(0, 0.05, size=len(data))
    data["market_trend"] = 0.20 * np.sin(2 * np.pi * data["day"] / 180) + 0.001 * data["day"] + rng.normal(0, 0.03, size=len(data))
    data["competitor_price"] = 100 + 12 * data["seasonality"] + 8 * data["market_trend"] + 5 * data["hotel_quality"] + rng.normal(0, 5, size=len(data))
    data["price"] = 90 + 10 * data["seasonality"] + 6 * data["market_trend"] + 0.45 * data["competitor_price"] + 4 * data["hotel_quality"] + rng.normal(0, 5, size=len(data))
    return data

def generate_true_revenue(data, seed=100):
    rng = np.random.default_rng(seed)
    result = data.copy()
    result["true_revenue"] = 5000 + 500 * result["price"] + 1200 * result["seasonality"] + 900 * result["market_trend"] + 200 * result["competitor_price"] + 1000 * result["hotel_quality"] + rng.normal(0, 2750, size=len(result))
    return result

def inject_fraud(data, fraud_magnitude=0.10, seed=190):
    rng = np.random.default_rng(seed)
    result = data.copy()
    season_z = (result["seasonality"] - result["seasonality"].mean()) / result["seasonality"].std()
    trend_z = (result["market_trend"] - result["market_trend"].mean()) / result["market_trend"].std()
    
    risk_index = -3.35 + 1.2 * season_z + 0.8 * trend_z
    result["fraud_probability"] = 1 / (1 + np.exp(-np.clip(risk_index, -500, 500)))
    result["fraud"] = rng.binomial(1, result["fraud_probability"], size=len(result))
    result["observed_revenue"] = result["true_revenue"].copy()
    
    fraud_mask = result["fraud"] == 1
    count = int(fraud_mask.sum())
    if count > 0:
        fraud_types = rng.choice(["suppression", "inflation"], size=count, p=[0.60, 0.40])
        magnitudes = rng.uniform(fraud_magnitude * 0.60, fraud_magnitude * 1.40, size=count)
        result.loc[fraud_mask, "fraud_type"] = fraud_types
        result.loc[fraud_mask, "realized_magnitude"] = magnitudes
        suppression = fraud_mask & (result["fraud_type"] == "suppression")
        inflation = fraud_mask & (result["fraud_type"] == "inflation")
        result.loc[suppression, "observed_revenue"] *= (1 - result.loc[suppression, "realized_magnitude"])
        result.loc[inflation, "observed_revenue"] *= (1 + result.loc[inflation, "realized_magnitude"])
    return result

def normal_pdf(x, mean=0.0, sd=1.0):
    return np.exp(-0.5 * ((x - mean) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))

def add_bayesian_score(data: pd.DataFrame, prior: float) -> pd.DataFrame:
    result = data.copy()
    z = result["z_residual"]
    likelihood_no_fraud = normal_pdf(z, mean=0, sd=1)
    likelihood_fraud = 0.60 * normal_pdf(z, mean=-1.5, sd=1.8) + 0.40 * normal_pdf(z, mean=1.5, sd=1.8)
    num = likelihood_fraud * prior
    result["posterior_fraud_probability"] = num / (num + likelihood_no_fraud * (1 - prior) + 1e-12)
    return result

def classification_metrics(data, threshold):
    if "fraud" not in data or data["fraud"].nunique() < 2: return None
    y_true = data["fraud"]
    scores = data["posterior_fraud_probability"]
    y_pred = scores >= threshold
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    
    pos = y_true.sum()
    neg = len(y_true) - pos
    ranks = scores.rank(method="average")
    auc = (ranks[y_true == 1].sum() - pos * (pos + 1) / 2) / (pos * neg) if pos and neg else 0.0
    return {"precision": precision, "recall": recall, "f1_score": f1, "auc": auc}

@st.cache_data(show_spinner=False)
def run_analysis(data: pd.DataFrame, prior: float, train_ratio: float, risk_threshold: float) -> dict:
    """整合直接分析流程，摒弃 worker.py 多进程"""
    # 1. 基础校验与时间处理
    df = data.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    req_cols = ["hotel_id", "price", "seasonality", "market_trend", "competitor_price", "observed_revenue"]
    for col in req_cols:
        if col not in df: raise DataValidationError(f"Missing required column: {col}")
    if "analysis_day" not in df:
        df["analysis_day"] = df["day"] if "day" in df else (pd.to_datetime(df["date"]) - pd.to_datetime(df["date"]).min()).dt.days
    
    df = df.sort_values(["analysis_day", "hotel_id"]).reset_index(drop=True)
    
    # 2. 划分训练/测试集
    unique_days = np.sort(df["analysis_day"].unique())
    split_day = float(unique_days[int(np.floor((len(unique_days) - 1) * train_ratio))])
    train = df[df["analysis_day"] <= split_day].copy()
    test = df[df["analysis_day"] > split_day].copy()
    
    # 3. 拟合因果 OLS 模型
    levels = sorted(train["hotel_id"].astype(str).unique().tolist())
    model = ExpectedRevenueModel(np.array([]), levels)
    design = model._design_matrix(train)
    target = train["observed_revenue"].to_numpy(dtype=float)
    coefficients, _, _, _ = np.linalg.lstsq(design, target, rcond=None)
    model.coefficients = coefficients
    
    # 4. 测试集评分
    test["expected_revenue"] = model.predict(test)
    test["residual"] = test["observed_revenue"] - test["expected_revenue"]
    center = float(np.median(test["residual"]))
    scale = 1.4826 * float(np.median(np.abs(test["residual"] - center))) or 1.0
    test["z_residual"] = (test["residual"] - center) / scale
    scored = add_bayesian_score(test, prior)
    
    # 5. 准备可视化 Payload
    scored["risk_flag"] = scored["posterior_fraud_probability"] >= risk_threshold
    scored["risk_direction"] = np.where(scored["risk_flag"], np.where(scored["z_residual"] >= 0, "High increase", "High decrease"), "Monitor")
    scored["action_point"] = np.select(
        [
            ~scored["risk_flag"],
            scored["risk_direction"] == "High increase",
            scored["risk_direction"] == "High decrease",
        ],
        [
            "Routine monitoring",
            "Check overstatement evidence",
            "Check understatement evidence",
        ],
        default="Targeted review",
    )
    
    chart_df = scored.groupby("analysis_day", as_index=False).agg(
        observed_revenue=("observed_revenue", "mean"),
        expected_revenue=("expected_revenue", "mean"),
        posterior=("posterior_fraud_probability", "max")
    )
    
    hist_counts, hist_edges = np.histogram(scored["posterior_fraud_probability"], bins=np.linspace(0, 1, 11))
    
    return {
        "summary": {
            "training_rows": len(train),
            "scored_rows": len(scored),
            "high_risk_records": int(scored["risk_flag"].sum()),
            "maximum_posterior": float(scored["posterior_fraud_probability"].max()),
            "hotels_scored": int(scored["hotel_id"].nunique()),
            "risk_threshold": risk_threshold,
        },
        "scored_data": scored,
        "chart": chart_df,
        "histogram": [{"from": hist_edges[i], "to": hist_edges[i+1], "count": c} for i, c in enumerate(hist_counts)],
        "metrics": classification_metrics(scored, risk_threshold),
        "priority_records": scored.nlargest(12, "posterior_fraud_probability").to_dict("records")
    }

# ==========================================
# 2. UI 组件与前端渲染
# ==========================================
def hotel_visual(result: dict | None) -> None:
    records = (result or {}).get("priority_records", [])[:12]
    windows = []
    for index in range(12):
        record = records[index] if index < len(records) else None
        if record:
            probability = float(record["posterior_fraud_probability"])
            risk = probability >= float(result["summary"]["risk_threshold"])
            css_class = "risk" if risk else "safe"
            label = f"Hotel {html.escape(str(record['hotel_id']))} &middot; {probability:.0%}"
        else:
            css_class = "idle"
            label = "Awaiting analysis"
        windows.append(f'<div class="window {css_class}" title="{label}"><span>{label}</span></div>')

    complete = " complete" if result else ""
    component = f"""
    <html><head><style>
    *{{box-sizing:border-box}} body{{margin:0;background:transparent;font-family:Arial,sans-serif;color:#17343d}}
    .scene{{position:relative;min-height:565px;border:1px solid #d9cebd;border-radius:24px;overflow:hidden;
      background:linear-gradient(#e9f3f1 0 58%,#dbe7dc 58% 100%)}}
    .sun{{position:absolute;right:9%;top:9%;width:72px;height:72px;border-radius:50%;background:#ffe8a8;box-shadow:0 0 35px #ffe4a2}}
    .cloud{{position:absolute;width:110px;height:24px;border-radius:30px;background:rgba(255,255,255,.7);top:16%;left:8%}}
    .cloud:after,.cloud:before{{content:'';position:absolute;background:inherit;border-radius:50%}}
    .cloud:before{{width:44px;height:44px;left:18px;bottom:0}} .cloud:after{{width:58px;height:58px;right:12px;bottom:0}}
    .ground{{position:absolute;left:0;right:0;bottom:0;height:28%;background:linear-gradient(#b8d1b7,#91b29a)}}
    .hotel{{position:absolute;width:min(78%,610px);height:440px;left:50%;bottom:36px;transform:translateX(-50%);
      background:linear-gradient(90deg,#dfd1bc,#f2eadc 18%,#e8dcc9 78%,#d2c2aa);border:1px solid #c4b396;
      box-shadow:0 25px 60px rgba(48,63,56,.25);border-radius:7px 7px 0 0}}
    .hotel:before{{content:'';position:absolute;left:-5%;right:-5%;top:-18px;height:22px;background:#d7c5aa;border:1px solid #bba889;border-radius:4px}}
    .sign{{position:absolute;top:19px;left:50%;transform:translateX(-50%);letter-spacing:.2em;font-weight:700;font-size:11px;white-space:nowrap}}
    .grid{{position:absolute;left:9%;right:9%;top:66px;display:grid;grid-template-columns:repeat(4,1fr);gap:26px 34px}}
    .window{{height:64px;border:8px solid #f6efe3;border-bottom-width:11px;border-radius:4px;background:#76aea9;
      box-shadow:inset 0 0 0 2px rgba(28,74,75,.28),0 4px 6px rgba(77,65,49,.2);position:relative;overflow:visible}}
    .window:after{{content:'';position:absolute;width:2px;top:0;bottom:0;left:50%;background:rgba(255,255,255,.55)}}
    .window span{{display:none;position:absolute;z-index:5;left:50%;bottom:72px;transform:translateX(-50%);white-space:nowrap;background:#17343d;color:white;padding:5px 8px;border-radius:5px;font-size:10px}}
    .window:hover span{{display:block}} .window.idle{{background:#87b9b6}}
    .complete .window.safe{{animation:safe .55s ease both}} .complete .window.risk{{animation:risk .7s ease both}}
    .complete .window:nth-child(n+5){{animation-delay:.75s}} .complete .window:nth-child(n+9){{animation-delay:1.5s}}
    @keyframes safe{{0%{{background:#76aea9;box-shadow:0 0 0 transparent}}100%{{background:#67b88b;box-shadow:0 0 20px rgba(75,177,120,.48)}}}}
    @keyframes risk{{0%,45%{{background:#76aea9}}60%{{background:#ff958c}}75%{{background:#cf443e}}100%{{background:#e2564e;box-shadow:0 0 27px rgba(224,74,66,.78)}}}}
    .beam{{display:none;position:absolute;z-index:6;left:4%;right:4%;height:4px;background:#4fcac0;box-shadow:0 0 16px 5px rgba(79,202,192,.52);top:58px}}
    .complete .beam{{display:block;animation:scan 2.3s ease-in-out forwards}} @keyframes scan{{from{{top:55px;opacity:0}}10%{{opacity:1}}90%{{opacity:1}}to{{top:353px;opacity:0}}}}
    .door{{position:absolute;left:50%;bottom:0;width:84px;height:86px;transform:translateX(-50%);background:#315c58;border:7px solid #f0e5d5;border-bottom:0;border-radius:44px 44px 0 0}}
    .awning{{position:absolute;left:calc(50% - 88px);bottom:85px;width:176px;height:26px;background:repeating-linear-gradient(90deg,#f7f0e3 0 22px,#7eaaa1 22px 44px);clip-path:polygon(8% 0,92% 0,100% 100%,0 100%)}}
    .caption{{position:absolute;left:16px;bottom:12px;color:#41655e;font-size:11px;font-weight:700;letter-spacing:.08em}}
    </style></head><body><div class="scene{complete}"><div class="sun"></div><div class="cloud"></div><div class="ground"></div>
    <div class="hotel"><div class="beam"></div><div class="sign">REVENUE AUDIT HOTEL</div>
    <div class="grid">{''.join(windows)}</div><div class="awning"></div><div class="door"></div></div>
    <div class="caption">{'LIVE RISK SCAN · COMPLETE' if result else 'READY FOR DATA'}</div></div></body></html>
    """
    components.html(component, height=580, scrolling=False)

def export_excel(scored: pd.DataFrame, result: dict) -> bytes:
    try:
        output = BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            scored.to_excel(writer, index=False, sheet_name="Scored_Records")
            pd.DataFrame([result["summary"]]).to_excel(writer, index=False, sheet_name="Summary")
        return output.getvalue()
    except Exception as e:
        # Fallback to CSV if openpyxl completely fails in some custom envs
        return scored.to_csv(index=False).encode('utf-8')

def render_results(result: dict) -> None:
    summary = result["summary"]
    scored = result["scored_data"].sort_values("posterior_fraud_probability", ascending=False)
    
    st.markdown("---")
    st.markdown('<div class="hero-kicker">ANALYSIS COMPLETE</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">Evidence ranked for human review.</h2>', unsafe_allow_html=True)
    st.markdown('<p class="section-copy">The values below come from the uploaded dataset and the Python model.</p>', unsafe_allow_html=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records scored", f"{summary['scored_rows']:,}", f"{summary['training_rows']:,} training rows")
    c2.metric("High-risk records", f"{summary['high_risk_records']:,}", f"Threshold {summary['risk_threshold']:.0%}")
    c3.metric("Maximum posterior", f"{summary['maximum_posterior']:.1%}", "Highest ranked record")
    c4.metric("Hotels scored", f"{summary['hotels_scored']:,}", "Held-out test period")

    overview, validation, method = st.tabs(["Risk overview", "Validation metrics", "How the model works"])
    
    with overview:
        left, right = st.columns([1.55, 1])
        chart_data = pd.DataFrame(result["chart"])
        
        with left:
            line_data = chart_data.melt(
                id_vars=["analysis_day", "posterior"],
                value_vars=["observed_revenue", "expected_revenue"],
                var_name="series", value_name="revenue",
            )
            line = alt.Chart(line_data).mark_line(strokeWidth=2.4).encode(
                x=alt.X("analysis_day:Q", title="Analysis day"),
                y=alt.Y("revenue:Q", title="Average revenue", scale=alt.Scale(zero=False)),
                color=alt.Color("series:N", scale=alt.Scale(domain=["observed_revenue", "expected_revenue"], range=["#d85850", "#167c78"]), legend=alt.Legend(title=None)),
                tooltip=["analysis_day:Q", "series:N", alt.Tooltip("revenue:Q", format=",.0f")],
            ).properties(height=310, title="Observed versus expected revenue")
            st.altair_chart(line, use_container_width=True)
            
        with right:
            histogram = pd.DataFrame(result["histogram"])
            histogram["risk_band"] = histogram.apply(lambda r: f"{r['from']:.1f}–{r['to']:.1f}", axis=1)
            bars = alt.Chart(histogram).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                x=alt.X("risk_band:N", title="Posterior probability", sort=None),
                y=alt.Y("count:Q", title="Records"),
                color=alt.condition(alt.datum.to >= summary["risk_threshold"], alt.value("#d85850"), alt.value("#66b9ac")),
                tooltip=["risk_band:N", "count:Q"],
            ).properties(height=310, title="Risk distribution")
            st.altair_chart(bars, use_container_width=True)

        st.markdown('<div class="table-title">High-risk audit queue</div>', unsafe_allow_html=True)
        display_columns = [c for c in ["hotel_id", "day", "date", "observed_revenue", "expected_revenue", "residual", "z_residual", "posterior_fraud_probability", "risk_direction", "action_point", "fraud"] if c in scored]
        st.dataframe(
            scored[display_columns].head(50), width="stretch", hide_index=True,
            column_config={
                "posterior_fraud_probability": st.column_config.ProgressColumn("Fraud-risk probability", min_value=0.0, max_value=1.0, format="%.1%%"),
                "observed_revenue": st.column_config.NumberColumn("Observed revenue", format="%,.0f"),
                "expected_revenue": st.column_config.NumberColumn("Expected revenue", format="%,.0f"),
                "residual": st.column_config.NumberColumn("Residual", format="%,.0f"),
                "z_residual": st.column_config.NumberColumn("Robust z-score", format="%.2f"),
            }
        )
        
        excel_data = export_excel(scored, result)
        file_mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" if len(excel_data) > 1000 else "text/csv"
        file_name = "hotel_revenue_audit_results.xlsx" if len(excel_data) > 1000 else "hotel_revenue_audit_results.csv"
        
        st.download_button("Download complete audit workbook", data=excel_data, file_name=file_name, mime=file_mime, width="stretch")

    with validation:
        if result.get("metrics"):
            m = result["metrics"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Precision", f"{m['precision']:.1%}")
            m2.metric("Recall", f"{m['recall']:.1%}")
            m3.metric("F1 score", f"{m['f1_score']:.3f}")
            m4.metric("AUC", f"{m['auc']:.3f}")
            st.caption("Metrics derived from the optional 'fraud' ground-truth label in dataset.")
        else:
            st.info("No validation metrics shown because the uploaded file has no `fraud` label.")

    with method:
        st.markdown("""
            <div class="model-note"><b>1. Historical calibration</b> — split the panel by time and fit expected revenue.<br>
            <b>2. Anomaly evidence</b> — robustly standardize the residual with the median and MAD.<br>
            <b>3. Bayesian prioritization</b> — convert evidence into posterior probability.</div>
        """, unsafe_allow_html=True)
        st.code("observed_revenue ~ price + seasonality + market_trend + competitor_price + C(hotel_id)", language="text")


# ==========================================
# 3. 页面主干流与事件处理
# ==========================================
load_css()
st.markdown('<div class="topbar"><div class="name">HOTEL REVENUE FRAUD DETECTION</div><div class="status">● MODEL READY</div></div>', unsafe_allow_html=True)
st.markdown('<div class="hero-kicker">CAUSAL AUDIT DATA ANALYTICS</div>', unsafe_allow_html=True)
st.markdown('<h1 class="hero-title">Turn revenue anomalies into an audit priority.</h1>', unsafe_allow_html=True)
st.markdown('<p class="hero-copy">Upload hotel revenue data, scan the property floor by floor, and use a causal fixed-effects model with Bayesian scoring to identify the records that deserve human review first.</p>', unsafe_allow_html=True)

controls, building = st.columns([0.72, 1.28], gap="large")

with controls:
    st.markdown('<h2 class="section-title">Start an analysis</h2>', unsafe_allow_html=True)
    uploaded = st.file_uploader("Hotel revenue dataset", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
    if st.button("Load synthetic demo", width="stretch"):
        st.session_state["demo_requested"] = True
        
    with st.expander("Analysis settings"):
        train_ratio = st.slider("Historical training share", 0.50, 0.90, 0.70, 0.05)
        risk_threshold = st.slider("Risk threshold", 0.10, 0.90, 0.30, 0.05)
        prior = st.slider("Prior fraud probability", 0.01, 0.30, 0.05, 0.01)
        
    analyze_clicked = st.button("Scan hotel revenue", type="primary", width="stretch")

    current_data = None
    if uploaded is not None:
        try:
            current_data = pd.read_excel(uploaded, engine="openpyxl") if uploaded.name.endswith(('.xlsx', '.xls')) else pd.read_csv(uploaded)
            st.success(f"Connected: {uploaded.name} · {len(current_data):,} rows")
        except Exception as e:
            st.error(f"Could not read the uploaded file. Please ensure it is a valid Excel/CSV. Error: {str(e)}")
    elif st.session_state.get("demo_requested"):
        base = generate_true_revenue(simulate_hotel_data(n_hotels=4, n_days=90))
        current_data = inject_fraud(base)
        st.success(f"Synthetic demo connected · {len(current_data):,} rows")

    # 运行分析
    if analyze_clicked:
        if current_data is None:
            st.warning("Upload a dataset or load the synthetic demo first.")
        else:
            with st.spinner("Calibrating expected revenue and scanning for anomalies…"):
                try:
                    st.session_state["analysis_result"] = run_analysis(current_data, prior, train_ratio, risk_threshold)
                except Exception as exc:
                    st.error(f"Analysis failed: {exc}")

with building:
    st.markdown('<div class="risk-legend"><span><i style="background:#67b88b"></i>Normal review</span><span><i style="background:#d85850"></i>Above risk threshold</span></div>', unsafe_allow_html=True)
    hotel_visual(st.session_state.get("analysis_result"))

if st.session_state.get("analysis_result"):
    render_results(st.session_state["analysis_result"])
