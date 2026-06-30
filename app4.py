"""
House Price Prediction — Streamlit App
A modern, dark-themed, portfolio-ready ML web app.
"""

import io
import datetime as dt

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="House Price Predictor | ML Dashboard",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CUSTOM CSS — DARK, MODERN, PROFESSIONAL
# ----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Poppins:wght@500;600;700;800&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Inter', sans-serif;
    }

    :root {
        --bg-main: #0b0f19;
        --bg-card: #131826;
        --bg-card-alt: #161c2d;
        --border-soft: #232a3d;
        --accent: #6366f1;
        --accent-2: #22d3ee;
        --accent-3: #34d399;
        --text-main: #e7e9ee;
        --text-dim: #8b93a7;
    }

    .stApp {
        background: radial-gradient(circle at 15% 0%, #161c30 0%, #0b0f19 45%, #090c14 100%);
        color: var(--text-main);
    }

    /* Hide default streamlit chrome, but never touch the header/sidebar toggle */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header[data-testid="stHeader"] {
        background: rgba(11,15,25,0.0);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10141f 0%, #0c0f18 100%);
        border-right: 1px solid var(--border-soft);
    }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

    /* Headings */
    h1, h2, h3 {
        font-family: 'Poppins', sans-serif !important;
        letter-spacing: -0.02em;
    }

    /* Hero banner */
    .hero-wrap {
        background: linear-gradient(135deg, rgba(99,102,241,0.18) 0%, rgba(34,211,238,0.10) 60%, rgba(11,15,25,0) 100%);
        border: 1px solid var(--border-soft);
        border-radius: 22px;
        padding: 2.2rem 2.4rem;
        margin-bottom: 1.6rem;
        position: relative;
        overflow: hidden;
    }
    .hero-title {
        font-family: 'Poppins', sans-serif;
        font-weight: 800;
        font-size: 2.4rem;
        background: linear-gradient(90deg, #ffffff 10%, #a5b4fc 60%, #67e8f9 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .hero-sub {
        color: var(--text-dim);
        font-size: 1.02rem;
        max-width: 640px;
    }
    .hero-badges span {
        display: inline-block;
        background: rgba(255,255,255,0.04);
        border: 1px solid var(--border-soft);
        color: var(--text-dim);
        font-size: 0.78rem;
        padding: 5px 12px;
        border-radius: 999px;
        margin-right: 8px;
        margin-top: 12px;
    }

    /* Generic card */
    .glass-card {
        background: var(--bg-card);
        border: 1px solid var(--border-soft);
        border-radius: 18px;
        padding: 1.4rem 1.5rem;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
    }

    /* KPI metric card */
    .kpi-card {
        background: linear-gradient(160deg, var(--bg-card) 0%, var(--bg-card-alt) 100%);
        border: 1px solid var(--border-soft);
        border-radius: 16px;
        padding: 1.1rem 1.3rem;
        text-align: left;
        transition: transform .15s ease, border-color .15s ease;
    }
    .kpi-card:hover { transform: translateY(-3px); border-color: #3a4565; }
    .kpi-label { color: var(--text-dim); font-size: 0.8rem; text-transform: uppercase; letter-spacing: .06em; }
    .kpi-value { font-family: 'Poppins', sans-serif; font-size: 1.55rem; font-weight: 700; margin-top: 4px; color: var(--text-main);}
    .kpi-icon { font-size: 1.4rem; opacity: 0.85; }

    /* Prediction result card */
    .predict-card {
        background: linear-gradient(135deg, #1c2440 0%, #161c30 55%, #101426 100%);
        border: 1px solid rgba(99,102,241,0.45);
        border-radius: 24px;
        padding: 2.2rem 2.4rem;
        text-align: center;
        box-shadow: 0 0 0 1px rgba(99,102,241,0.08), 0 20px 60px rgba(99,102,241,0.15);
    }
    .predict-label {
        color: var(--text-dim);
        text-transform: uppercase;
        letter-spacing: .14em;
        font-size: 0.82rem;
        margin-bottom: 6px;
    }
    .predict-value {
        font-family: 'Poppins', sans-serif;
        font-weight: 800;
        font-size: 3.1rem;
        background: linear-gradient(90deg, #93c5fd 0%, #67e8f9 50%, #6ee7b7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 4px 0 10px 0;
    }
    .predict-range { color: var(--text-dim); font-size: 0.92rem; }

    /* Pills */
    .pill {
        display: inline-block;
        padding: 4px 13px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin: 3px 5px 3px 0;
    }
    .pill-indigo { background: rgba(99,102,241,0.15); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.35); }
    .pill-cyan { background: rgba(34,211,238,0.12); color: #67e8f9; border: 1px solid rgba(34,211,238,0.3); }
    .pill-green { background: rgba(52,211,153,0.12); color: #6ee7b7; border: 1px solid rgba(52,211,153,0.3); }

    /* Section title */
    .section-title {
        font-family: 'Poppins', sans-serif;
        font-weight: 700;
        font-size: 1.25rem;
        margin: 1.6rem 0 0.7rem 0;
        color: var(--text-main);
        display: flex;
        align-items: center;
        gap: 8px;
    }

    /* Inputs */
    div[data-baseweb="select"] > div, .stNumberInput input, .stSlider {
        border-radius: 10px !important;
    }

    /* Buttons */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, #6366f1 0%, #22d3ee 100%);
        color: #0b0f19;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        padding: 0.65rem 1.3rem;
        transition: filter .15s ease, transform .15s ease;
        width: 100%;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        filter: brightness(1.08);
        transform: translateY(-1px);
        color: #0b0f19;
    }

    /* Dataframe */
    .stDataFrame { border-radius: 14px; overflow: hidden; border: 1px solid var(--border-soft); }

    /* Footer */
    .footer-note {
        text-align: center;
        color: var(--text-dim);
        font-size: 0.82rem;
        padding: 2rem 0 1rem 0;
        border-top: 1px solid var(--border-soft);
        margin-top: 2.5rem;
    }
    .footer-note a { color: #93c5fd; text-decoration: none; }

    hr { border-color: var(--border-soft); }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# DATA / MODEL LOADING
# ----------------------------------------------------------------------------
FEATURE_ORDER = [
    "Area_SqFt", "Rooms", "Build_Year",
    "Location", "Street_Type", "Furnishing", "Property_Type", "Has_Pool",
]


@st.cache_resource
def load_artifacts():
    model = joblib.load("house_model.pkl")
    scaler = joblib.load("scaler.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
    return model, scaler, label_encoders


@st.cache_data
def load_data():
    df = pd.read_csv("House_price.csv")
    return df


try:
    model, scaler, label_encoders = load_artifacts()
    df = load_data()
    ARTIFACTS_OK = True
except Exception as e:
    ARTIFACTS_OK = False
    LOAD_ERROR = str(e)

# ----------------------------------------------------------------------------
# SIDEBAR — INPUTS
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🏠 House Configuration")
    st.caption("Tune the property attributes, then predict its market price.")
    st.markdown("---")

    if ARTIFACTS_OK:
        locations = list(label_encoders["Location"].classes_)
        street_types = list(label_encoders["Street_Type"].classes_)
        furnishing_opts = [c for c in label_encoders["Furnishing"].classes_ if isinstance(c, str)]
        property_types = list(label_encoders["Property_Type"].classes_)
        pool_opts = list(label_encoders["Has_Pool"].classes_)
    else:
        locations, street_types, furnishing_opts, property_types, pool_opts = ([], [], [], [], [])

    area = st.slider("📐 Area (Sq.Ft)", min_value=700, max_value=6000, value=2200, step=10)
    rooms = st.slider("🛏️ Rooms", min_value=2, max_value=7, value=4, step=1)
    build_year = st.slider("📅 Build Year", min_value=1985, max_value=2024, value=2010, step=1)

    st.markdown("##### Location & Type")
    location = st.selectbox("📍 Location", locations)
    property_type = st.selectbox("🏘️ Property Type", property_types)
    street_type = st.selectbox("🛣️ Street Type", street_types)

    st.markdown("##### Amenities")
    furnishing = st.selectbox("🛋️ Furnishing", furnishing_opts)
    has_pool = st.radio("🏊 Has Pool", pool_opts, horizontal=True)

    st.markdown("---")
    predict_btn = st.button("🔮 Predict Price", use_container_width=True)
    st.markdown(
        "<div style='text-align:center; color:#8b93a7; font-size:0.78rem; margin-top:8px;'>"
        "Powered by Random Forest Regressor</div>",
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------------
# HERO HEADER
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-title">🏠 House Price Intelligence</div>
        <div class="hero-sub">
            An end-to-end machine learning dashboard that predicts residential property prices,
            explores market trends, and explains model decisions — built for real estate analytics.
        </div>
        <div class="hero-badges">
            <span>🤖 Random Forest Regressor</span>
            <span>📊 Interactive Plotly Analytics</span>
            <span>🧠 Feature Importance</span>
            <span>📄 Exportable Reports</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not ARTIFACTS_OK:
    st.error(
        "Could not load model artifacts (house_model.pkl, scaler.pkl, label_encoders.pkl, "
        "House_price.csv). Make sure they sit in the same folder as app.py.\n\n"
        f"Details: {LOAD_ERROR if 'LOAD_ERROR' in dir() else ''}"
    )
    st.stop()

# ----------------------------------------------------------------------------
# TOP KPI ROW (dataset-level stats)
# ----------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)
kpi_data = [
    ("🏘️", "Listings Analyzed", f"{df.shape[0]:,}"),
    ("💰", "Avg. Price", f"₹{df['Price'].mean():,.0f}"),
    ("📐", "Avg. Area", f"{df['Area_SqFt'].mean():,.0f} sqft"),
    ("📍", "Locations Covered", f"{df['Location'].nunique()}"),
]
for col, (icon, label, value) in zip([k1, k2, k3, k4], kpi_data):
    with col:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# PREDICTION LOGIC
# ----------------------------------------------------------------------------
def encode_input():
    row = {
        "Area_SqFt": area,
        "Rooms": rooms,
        "Build_Year": build_year,
        "Location": label_encoders["Location"].transform([location])[0],
        "Street_Type": label_encoders["Street_Type"].transform([street_type])[0],
        "Furnishing": label_encoders["Furnishing"].transform([furnishing])[0],
        "Property_Type": label_encoders["Property_Type"].transform([property_type])[0],
        "Has_Pool": label_encoders["Has_Pool"].transform([has_pool])[0],
    }
    return pd.DataFrame([row])[FEATURE_ORDER]


def predict_price():
    X_input = encode_input()
    pred = model.predict(X_input)[0]
    # uncertainty band from individual tree predictions (Random Forest)
    try:
        tree_preds = np.array([t.predict(X_input.values)[0] for t in model.estimators_])
        low, high = np.percentile(tree_preds, [10, 90])
    except Exception:
        low, high = pred * 0.92, pred * 1.08
    return pred, low, high


if "last_pred" not in st.session_state:
    st.session_state.last_pred = None

if predict_btn:
    pred, low, high = predict_price()
    st.session_state.last_pred = {
        "price": pred, "low": low, "high": high,
        "inputs": dict(area=area, rooms=rooms, build_year=build_year, location=location,
                        street_type=street_type, furnishing=furnishing,
                        property_type=property_type, has_pool=has_pool),
        "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

# ----------------------------------------------------------------------------
# PREDICTION CARD
# ----------------------------------------------------------------------------
st.markdown('<div class="section-title">🔮 Price Prediction</div>', unsafe_allow_html=True)

pred_col, summary_col = st.columns([1.3, 1])

with pred_col:
    if st.session_state.last_pred:
        p = st.session_state.last_pred
        st.markdown(
            f"""
            <div class="predict-card">
                <div class="predict-label">Estimated Market Value</div>
                <div class="predict-value">₹ {p['price']:,.0f}</div>
                <div class="predict-range">Likely range: ₹{p['low']:,.0f} — ₹{p['high']:,.0f}</div>
                <div style="margin-top:16px;">
                    <span class="pill pill-indigo">{p['inputs']['property_type']}</span>
                    <span class="pill pill-cyan">{p['inputs']['location']}</span>
                    <span class="pill pill-green">{p['inputs']['rooms']} Rooms</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="predict-card">
                <div class="predict-label">No Prediction Yet</div>
                <div class="predict-value" style="font-size:1.6rem;">Configure inputs & click Predict</div>
                <div class="predict-range">Use the sidebar to describe the property.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with summary_col:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("##### 📋 Current Configuration")
    cfg = pd.DataFrame(
        {
            "Attribute": ["Area", "Rooms", "Build Year", "Location", "Property Type",
                          "Street Type", "Furnishing", "Pool"],
            "Value": [f"{area} sqft", rooms, build_year, location, property_type,
                      street_type, furnishing, has_pool],
        }
    )
    st.dataframe(cfg, hide_index=True, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PDF REPORT GENERATOR
# ----------------------------------------------------------------------------
def generate_pdf_report(p, df):
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2.2 * cm, rightMargin=2.2 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
    )
    styles = getSampleStyleSheet()

    navy = colors.HexColor("#161c30")
    indigo = colors.HexColor("#4f46e5")
    cyan = colors.HexColor("#0891b2")
    dim = colors.HexColor("#5b6478")

    title_style = ParagraphStyle("TitleX", parent=styles["Title"], fontSize=22,
                                  textColor=navy, spaceAfter=4, alignment=TA_LEFT)
    sub_style = ParagraphStyle("SubX", parent=styles["Normal"], fontSize=10,
                                textColor=dim, spaceAfter=14)
    h2_style = ParagraphStyle("H2X", parent=styles["Heading2"], fontSize=13,
                               textColor=indigo, spaceBefore=14, spaceAfter=8)
    price_style = ParagraphStyle("PriceX", parent=styles["Title"], fontSize=30,
                                  textColor=cyan, alignment=TA_CENTER, spaceAfter=2)
    range_style = ParagraphStyle("RangeX", parent=styles["Normal"], fontSize=10,
                                  textColor=dim, alignment=TA_CENTER, spaceAfter=14)
    label_style = ParagraphStyle("LabelX", parent=styles["Normal"], fontSize=9,
                                  textColor=dim, alignment=TA_CENTER, spaceAfter=2)
    body_style = ParagraphStyle("BodyX", parent=styles["Normal"], fontSize=10,
                                 textColor=colors.HexColor("#1f2433"), leading=14)
    foot_style = ParagraphStyle("FootX", parent=styles["Normal"], fontSize=8,
                                 textColor=dim, alignment=TA_CENTER)

    story = []
    story.append(Paragraph("House Price Prediction Report", title_style))
    story.append(Paragraph(f"Generated on {p['timestamp']}", sub_style))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#e2e5ee"), thickness=1))

    story.append(Spacer(1, 16))
    story.append(Paragraph("ESTIMATED MARKET VALUE", label_style))
    story.append(Paragraph(f"₹ {p['price']:,.0f}", price_style))
    story.append(Paragraph(f"Likely range: ₹{p['low']:,.0f} — ₹{p['high']:,.0f}", range_style))

    story.append(Paragraph("Property Configuration", h2_style))
    inp = p["inputs"]
    table_data = [
        ["Attribute", "Value"],
        ["Area (Sq.Ft)", f"{inp['area']:,}"],
        ["Rooms", str(inp["rooms"])],
        ["Build Year", str(inp["build_year"])],
        ["Location", inp["location"]],
        ["Property Type", inp["property_type"]],
        ["Street Type", inp["street_type"]],
        ["Furnishing", inp["furnishing"]],
        ["Has Pool", inp["has_pool"]],
    ]
    t = Table(table_data, colWidths=[7 * cm, 8 * cm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), navy),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6fb")]),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#dfe3ee")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
    ]))
    story.append(t)

    story.append(Paragraph("Model & Methodology", h2_style))
    story.append(Paragraph(
        f"This estimate was produced by a Random Forest Regressor trained on "
        f"{df.shape[0]:,} historical property listings, using area, room count, build year, "
        f"location, street type, furnishing, property type, and pool availability as "
        f"predictive features. The likely range reflects the 10th&ndash;90th percentile "
        f"spread of predictions across the individual decision trees in the forest, "
        f"giving a simple measure of prediction uncertainty.",
        body_style,
    ))

    story.append(Spacer(1, 10))
    story.append(Paragraph("Market Context", h2_style))
    avg_price = df["Price"].mean()
    diff_pct = (p["price"] - avg_price) / avg_price * 100
    direction = "above" if diff_pct >= 0 else "below"
    story.append(Paragraph(
        f"The predicted price is approximately {abs(diff_pct):.1f}% {direction} the "
        f"dataset's average price of ₹{avg_price:,.0f} across all {df.shape[0]:,} listings.",
        body_style,
    ))

    story.append(Spacer(1, 24))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#e2e5ee"), thickness=1))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Generated by House Price Intelligence Dashboard · Streamlit + Plotly + Scikit-learn",
        foot_style,
    ))

    doc.build(story)
    buf.seek(0)
    return buf



if st.session_state.last_pred:
    p = st.session_state.last_pred
    report_md = f"""# 🏠 House Price Prediction Report

**Generated:** {p['timestamp']}

## Predicted Value
- **Estimated Price:** ₹{p['price']:,.0f}
- **Likely Range (10th–90th percentile):** ₹{p['low']:,.0f} — ₹{p['high']:,.0f}

## Property Configuration
| Attribute | Value |
|---|---|
| Area (Sq.Ft) | {p['inputs']['area']} |
| Rooms | {p['inputs']['rooms']} |
| Build Year | {p['inputs']['build_year']} |
| Location | {p['inputs']['location']} |
| Property Type | {p['inputs']['property_type']} |
| Street Type | {p['inputs']['street_type']} |
| Furnishing | {p['inputs']['furnishing']} |
| Has Pool | {p['inputs']['has_pool']} |

## Model
Random Forest Regressor trained on {df.shape[0]:,} historical listings.

---
*Generated by House Price Intelligence Dashboard.*
"""
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            "📄 Download Report (.pdf)",
            data=generate_pdf_report(p, df),
            file_name=f"house_price_report_{dt.datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "⬇️ Download Report (.md)",
            data=report_md,
            file_name=f"house_price_report_{dt.datetime.now().strftime('%Y%m%d_%H%M')}.md",
            mime="text/markdown",
            use_container_width=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# PLOTLY THEME HELPER
# ----------------------------------------------------------------------------
PLOTLY_TEMPLATE = "plotly_dark"
PAPER_BG = "#131826"
PLOT_BG = "#131826"
ACCENT_SCALE = ["#6366f1", "#22d3ee", "#34d399", "#fbbf24", "#f87171", "#a78bfa"]


def style_fig(fig, height=380):
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color="#e7e9ee", family="Inter"),
        margin=dict(l=10, r=10, t=50, b=10),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#232a3d", zerolinecolor="#232a3d")
    fig.update_yaxes(gridcolor="#232a3d", zerolinecolor="#232a3d")
    return fig


# ----------------------------------------------------------------------------
# DASHBOARD TABS
# ----------------------------------------------------------------------------
st.markdown('<div class="section-title">📊 Market Analytics Dashboard</div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 Price Trends", "🗺️ Location Insights", "🏘️ Property Mix", "🧠 Model Insights"]
)

with tab1:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="Price", nbins=40, title="House Price Distribution",
                            color_discrete_sequence=[ACCENT_SCALE[0]])
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.scatter(df, x="Area_SqFt", y="Price", color="Rooms",
                          title="Area vs Price (colored by Rooms)",
                          color_continuous_scale=px.colors.sequential.Tealgrn)
        st.plotly_chart(style_fig(fig), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig = px.box(df, x="Property_Type", y="Price", color="Property_Type",
                     title="Price Spread by Property Type", color_discrete_sequence=ACCENT_SCALE)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c4:
        df_year = df.copy()
        df_year["Decade"] = (df_year["Build_Year"] // 10) * 10
        avg_by_decade = df_year.groupby("Decade", as_index=False)["Price"].mean()
        fig = px.line(avg_by_decade, x="Decade", y="Price", markers=True,
                      title="Avg. Price by Build Decade",
                      color_discrete_sequence=[ACCENT_SCALE[2]])
        st.plotly_chart(style_fig(fig), use_container_width=True)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        loc_avg = df.groupby("Location", as_index=False)["Price"].mean().sort_values("Price", ascending=False)
        fig = px.bar(loc_avg, x="Location", y="Price", color="Price",
                     title="Average Price by Location", color_continuous_scale="Tealgrn")
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        street_avg = df.groupby("Street_Type", as_index=False)["Price"].mean().sort_values("Price", ascending=False)
        fig = px.bar(street_avg, x="Street_Type", y="Price", color="Price",
                     title="Average Price by Street Type", color_continuous_scale="Purples")
        st.plotly_chart(style_fig(fig), use_container_width=True)

    fig = px.bar(
        df.groupby(["Location", "Property_Type"], as_index=False)["Price"].mean(),
        x="Location", y="Price", color="Property_Type", barmode="group",
        title="Avg. Price by Location & Property Type", color_discrete_sequence=ACCENT_SCALE,
    )
    st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

with tab3:
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(df, names="Property_Type", title="Property Type Distribution",
                     color_discrete_sequence=ACCENT_SCALE, hole=0.45)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c2:
        fig = px.pie(df, names="Furnishing", title="Furnishing Status",
                     color_discrete_sequence=ACCENT_SCALE, hole=0.45)
        st.plotly_chart(style_fig(fig), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        pool_counts = df["Has_Pool"].value_counts().reset_index()
        pool_counts.columns = ["Has_Pool", "count"]
        fig = px.bar(pool_counts, x="Has_Pool", y="count", color="Has_Pool",
                     title="Pool Availability", color_discrete_sequence=ACCENT_SCALE)
        fig.update_layout(showlegend=False)
        st.plotly_chart(style_fig(fig), use_container_width=True)
    with c4:
        fig = px.histogram(df, x="Rooms", title="Room Count Distribution",
                            color_discrete_sequence=[ACCENT_SCALE[1]])
        st.plotly_chart(style_fig(fig), use_container_width=True)

with tab4:
    c1, c2 = st.columns([1.1, 1])
    with c1:
        importance = pd.DataFrame({
            "Feature": FEATURE_ORDER,
            "Importance": model.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig = px.bar(importance, x="Importance", y="Feature", orientation="h",
                     color="Importance", title="Feature Importance (Random Forest)",
                     color_continuous_scale="Tealgrn")
        st.plotly_chart(style_fig(fig, height=420), use_container_width=True)
    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("##### 🧠 What drives the price?")
        top_feats = importance.sort_values("Importance", ascending=False).head(3)
        for _, r in top_feats.iterrows():
            st.markdown(
                f"**{r['Feature']}** — contributes **{r['Importance']*100:.1f}%** "
                f"of the model's decision weight."
            )
        st.markdown("---")
        st.markdown(
            "The Random Forest Regressor aggregates predictions from many decision "
            "trees trained on historical listings, ranking features by how much they "
            "reduce prediction error when split on."
        )
        st.markdown("</div>", unsafe_allow_html=True)

    num_cols = df.select_dtypes(include=np.number).columns
    fig = px.imshow(df[num_cols].corr(), text_auto=".2f", color_continuous_scale="RdBu_r",
                     title="Correlation Heatmap")
    st.plotly_chart(style_fig(fig, height=420), use_container_width=True)

# ----------------------------------------------------------------------------
# RAW DATA EXPLORER
# ----------------------------------------------------------------------------
with st.expander("🔎 Explore Raw Dataset"):
    st.dataframe(df, use_container_width=True, height=320)
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Download Full Dataset (.csv)", data=csv,
                        file_name="house_price_dataset.csv", mime="text/csv")

# ----------------------------------------------------------------------------
# FOOTER
# ----------------------------------------------------------------------------
st.markdown(
    """
    <div class="footer-note">
        Built with Streamlit, Plotly &amp; Scikit-learn · House Price Intelligence Dashboard
        <br>Designed for portfolio &amp; LinkedIn showcase 🚀
    </div>
    """,
    unsafe_allow_html=True,
)