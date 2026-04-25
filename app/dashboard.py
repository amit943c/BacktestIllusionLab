"""
Backtest Illusion Lab — Streamlit Dashboard

Multi-page research dashboard for exploring false discovery in backtesting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is on the path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Backtest Illusion Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1a1a2e;
        margin-bottom: 0;
        letter-spacing: -0.02em;
    }

    .sub-header {
        font-size: 1rem;
        color: #666;
        margin-top: -10px;
        margin-bottom: 20px;
    }

    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 12px;
        padding: 20px;
        color: white;
        text-align: center;
        margin: 5px;
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin: 5px 0;
    }

    .metric-label {
        font-size: 0.85rem;
        opacity: 0.85;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .insight-box {
        background: #f8f9fa;
        border-left: 4px solid #e74c3c;
        padding: 15px 20px;
        margin: 15px 0;
        border-radius: 0 8px 8px 0;
        font-size: 0.95rem;
        color: #333;
    }

    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }

    div[data-testid="stSidebar"] .stMarkdown {
        color: #e0e0e0;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }

    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 16px;
    }
</style>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────
@st.cache_data
def load_data():
    """Load all pre-computed results from the outputs directory."""
    import pandas as pd

    tables_dir = PROJECT_ROOT / "outputs" / "tables"
    data = {}

    files = {
        "full_summary": "full_summary.csv",
        "top_strategies": "top_strategies.csv",
        "summary_stats": "summary_statistics.csv",
        "false_discovery": "false_discovery_probabilities.csv",
        "best_of_n": "best_of_n_analysis.csv",
        "is_oos": "is_vs_oos_comparison.csv",
    }

    for key, fname in files.items():
        path = tables_dir / fname
        if path.exists():
            data[key] = pd.read_csv(path)
        else:
            data[key] = None

    return data


def check_data_available(data: dict) -> bool:
    return data.get("full_summary") is not None


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔬 Backtest Illusion Lab")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "📊 Overview",
            "📈 Strategy Distributions",
            "🎯 Best-of-N Illusion",
            "🔄 IS vs OOS",
            "💰 Transaction Costs",
            "📋 Reports & Tables",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<small style='color: #888;'>A research platform studying "
        "false discovery in backtesting</small>",
        unsafe_allow_html=True,
    )


# ── Load data ─────────────────────────────────────────────────
data = load_data()

if not check_data_available(data):
    st.markdown('<p class="main-header">Backtest Illusion Lab</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Research Platform for False Discovery in Backtesting</p>', unsafe_allow_html=True)

    st.warning(
        "**No experiment results found.** Run the pipeline first:\n\n"
        "```bash\npython main.py --quick\n```\n\n"
        "Then reload this dashboard."
    )
    st.stop()

df = data["full_summary"]

# ── Page: Overview ────────────────────────────────────────────
if page == "📊 Overview":
    st.markdown('<p class="main-header">Backtest Illusion Lab</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">'
        'Studying how random signals produce seemingly attractive backtests'
        '</p>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="insight-box">'
        '<strong>Core Finding:</strong> Even with noisy candidate signals, '
        'a researcher who tests enough strategies will inevitably find '
        'several that appear to deliver strong performance. This is not '
        'evidence of alpha — it is the mechanical consequence of selection from a distribution.'
        '</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Strategies Tested", f"{len(df):,}")
    with col2:
        st.metric("Best Candidate Sharpe", f"{df['sharpe'].max():.2f}")
    with col3:
        st.metric("Median Sharpe", f"{df['sharpe'].median():.2f}")
    with col4:
        pct = (df["sharpe"] > 1.0).mean() * 100
        st.metric("% with Sharpe > 1.0", f"{pct:.1f}%")

    st.markdown("### Sharpe Ratio Distribution")
    chart_path = PROJECT_ROOT / "outputs" / "charts" / "sharpe_histogram.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)
    else:
        import plotly.express as px
        fig = px.histogram(
            df, x="sharpe", nbins=50,
            title="Distribution of Sharpe Ratios Across Candidate Strategies",
            labels={"sharpe": "Sharpe Ratio"},
            color_discrete_sequence=["#3498DB"],
        )
        fig.add_vline(x=df["sharpe"].median(), line_dash="dash",
                       annotation_text=f"Median: {df['sharpe'].median():.2f}")
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        chart_path = PROJECT_ROOT / "outputs" / "charts" / "cagr_histogram.png"
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)

    with col2:
        chart_path = PROJECT_ROOT / "outputs" / "charts" / "drawdown_distribution.png"
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)


# ── Page: Strategy Distributions ──────────────────────────────
elif page == "📈 Strategy Distributions":
    st.markdown("## Strategy Performance Distributions")

    import plotly.express as px
    import plotly.graph_objects as go

    metric = st.selectbox(
        "Select metric to analyze",
        ["sharpe", "cagr", "max_drawdown", "sortino", "ann_volatility", "avg_turnover"],
    )

    fig = px.histogram(
        df, x=metric, nbins=50,
        title=f"Distribution of {metric.replace('_', ' ').title()}",
        color_discrete_sequence=["#3498DB"],
        marginal="box",
    )
    fig.update_layout(template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Percentile Summary")
    if data.get("summary_stats") is not None:
        st.dataframe(data["summary_stats"], use_container_width=True)
    else:
        percentiles = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
        pct_data = {
            f"p{int(p*100)}": [df[metric].quantile(p)]
            for p in percentiles
        }
        st.dataframe(
            __import__("pandas").DataFrame(pct_data, index=[metric]),
            use_container_width=True,
        )

    st.markdown("### By Signal Type")
    if "signal_type" in df.columns:
        fig2 = px.box(
            df, x="signal_type", y=metric,
            title=f"{metric.replace('_', ' ').title()} by Signal Type",
            color="signal_type",
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig2.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)


# ── Page: Best-of-N Illusion ─────────────────────────────────
elif page == "🎯 Best-of-N Illusion":
    st.markdown("## The Best-of-N Illusion")
    st.markdown(
        '<div class="insight-box">'
        "When you test N strategies and pick the best, the winner's backtest "
        "is systematically inflated. This chart shows exactly how much."
        "</div>",
        unsafe_allow_html=True,
    )

    chart_path = PROJECT_ROOT / "outputs" / "charts" / "best_of_n.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)

    if data.get("best_of_n") is not None:
        st.markdown("### Best-of-N Analysis Table")
        st.dataframe(data["best_of_n"], use_container_width=True)

    st.markdown("### False Discovery Heatmap")
    chart_path = PROJECT_ROOT / "outputs" / "charts" / "false_discovery_heatmap.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)

    if data.get("false_discovery") is not None:
        st.markdown("### False Discovery Probability Table")
        st.dataframe(data["false_discovery"], use_container_width=True)


# ── Page: IS vs OOS ──────────────────────────────────────────
elif page == "🔄 IS vs OOS":
    st.markdown("## In-Sample vs Out-of-Sample Analysis")
    st.markdown(
        '<div class="insight-box">'
        "Strategies that look exceptional in-sample almost always degrade "
        "out-of-sample. The gap between IS and OOS performance is the clearest "
        "indicator of overfitting."
        "</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        chart_path = PROJECT_ROOT / "outputs" / "charts" / "is_vs_oos.png"
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)

    with col2:
        chart_path = PROJECT_ROOT / "outputs" / "charts" / "is_vs_oos_scatter_sharpe.png"
        if chart_path.exists():
            st.image(str(chart_path), use_container_width=True)

    if data.get("is_oos") is not None:
        st.markdown("### IS vs OOS Comparison Table (Top Strategies)")
        st.dataframe(data["is_oos"], use_container_width=True)

        if "degradation" in data["is_oos"].columns:
            avg_deg = data["is_oos"]["degradation"].mean()
            st.metric(
                "Average Sharpe Degradation (IS → OOS)",
                f"{avg_deg:.2f}",
                delta=f"{avg_deg:.2f}",
                delta_color="inverse",
            )


# ── Page: Transaction Costs ──────────────────────────────────
elif page == "💰 Transaction Costs":
    st.markdown("## Transaction Cost Impact")
    st.markdown(
        '<div class="insight-box">'
        "Transaction costs are the great equalizer. They turn paper performance "
        "into implementation reality for high-turnover strategies."
        "</div>",
        unsafe_allow_html=True,
    )

    chart_path = PROJECT_ROOT / "outputs" / "charts" / "cost_impact.png"
    if chart_path.exists():
        st.image(str(chart_path), use_container_width=True)

    if "cost_drag_sharpe" in df.columns:
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric(
                "Avg Sharpe Drag (costs)",
                f"{df['cost_drag_sharpe'].mean():.3f}",
            )
        with col2:
            st.metric(
                "Avg CAGR Drag (costs)",
                f"{df['cost_drag_cagr'].mean()*100:.2f}%",
            )
        with col3:
            st.metric(
                "Avg Turnover",
                f"{df['avg_turnover'].mean()*100:.1f}%",
            )

    import plotly.express as px
    if "avg_turnover" in df.columns and "cagr" in df.columns:
        fig = px.scatter(
            df, x="avg_turnover", y="cagr",
            color="signal_type" if "signal_type" in df.columns else None,
            title="Turnover vs. Net CAGR",
            labels={"avg_turnover": "Average Turnover", "cagr": "CAGR"},
            opacity=0.5,
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)


# ── Page: Reports & Tables ───────────────────────────────────
elif page == "📋 Reports & Tables":
    st.markdown("## Reports & Exported Data")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Top Strategies", "Summary Statistics",
        "Full Summary", "Reports",
    ])

    with tab1:
        if data.get("top_strategies") is not None:
            st.markdown("### Top 10 Candidate Strategies by Sharpe Ratio")
            st.dataframe(data["top_strategies"], use_container_width=True)

    with tab2:
        if data.get("summary_stats") is not None:
            st.markdown("### Distribution Summary Statistics")
            st.dataframe(data["summary_stats"], use_container_width=True)

    with tab3:
        st.markdown("### Full Strategy Summary")
        st.dataframe(df, use_container_width=True)

        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Full Summary CSV",
            data=csv,
            file_name="full_summary.csv",
            mime="text/csv",
        )

    with tab4:
        reports_dir = PROJECT_ROOT / "outputs" / "reports"
        report_files = [
            ("Main Findings Report", "main_findings_report.md"),
            ("False Discovery Report", "false_discovery_report.md"),
        ]
        for title, fname in report_files:
            path = reports_dir / fname
            if path.exists():
                with st.expander(title):
                    st.markdown(path.read_text())
