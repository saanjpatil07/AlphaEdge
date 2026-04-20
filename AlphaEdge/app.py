# app.py
# AlphaEdge — Main Dashboard
# Run with:  streamlit run app.py
#
# This is the entry point. It ties together:
#   data_loader.py  → fetch data, compute returns
#   optimizer.py    → run Classical MV and Constrained MV
#   charts.py       → all visualizations

import streamlit as st
import numpy as np
import pandas as pd

from data_loader import (
    fetch_stock_data,
    compute_returns,
    get_stats,
    train_test_split_returns,
)
from optimizer import (
    classical_mv,
    constrained_mv,
    compute_efficient_frontier,
    compute_sharpe_ratio,
    compute_max_drawdown,
    compute_cumulative_returns,
)
from charts import (
    plot_efficient_frontier,
    plot_weights,
    plot_cumulative_returns,
    plot_covariance_heatmap,
    plot_daily_returns,
    plot_risk_return_comparison,
)

# ────────────────────────────────────────────────
# PAGE CONFIG
# ────────────────────────────────────────────────
st.set_page_config(
    page_title="AlphaEdge",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS for a clean, dark, modern look ──
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0F1117; }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1E2130;
        border-right: 1px solid rgba(255,255,255,0.05);
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background-color: #1E2130;
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 12px;
        padding: 16px;
    }

    /* Header text */
    h1, h2, h3 { color: #E0E0E0 !important; }

    /* Divider */
    hr { border-color: rgba(255,255,255,0.08) !important; }

    /* Tab styling */
    .stTabs [role="tab"] { color: #A0A0A0; font-size: 14px; }
    .stTabs [aria-selected="true"] { color: #4F8EF7 !important; border-bottom-color: #4F8EF7 !important; }
</style>
""", unsafe_allow_html=True)


# ────────────────────────────────────────────────
# SIDEBAR — User Inputs
# ────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/color/96/stocks-growth.png", width=60)
    st.title("AlphaEdge")
    st.caption("Multi-Constraint Portfolio Optimization")
    st.divider()

    # Preset portfolios for convenience
    preset = st.selectbox("Quick Preset", [
        "Custom",
        "Nifty 50 Mix (India)",
        "US Tech Giants",
        "Diversified Global",
    ])

    PRESETS = {
        "Nifty 50 Mix (India)": [
            "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS",
            "ICICIBANK.NS", "ITC.NS", "HINDUNILVR.NS", "SBIN.NS"
        ],
        "US Tech Giants": [
            "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA"
        ],
        "Diversified Global": [
            "AAPL", "MSFT", "JNJ", "JPM", "XOM", "GLD", "TLT"
        ],
    }

    if preset != "Custom":
        default_tickers = ", ".join(PRESETS[preset])
    else:
        default_tickers = "AAPL, MSFT, GOOGL, AMZN, JNJ, JPM, XOM"

    ticker_input = st.text_area(
        "Stock Tickers (comma separated)",
        value=default_tickers,
        height=100,
        help="Enter Yahoo Finance ticker symbols. Indian stocks need .NS suffix."
    )

    period = st.selectbox(
        "Data Period",
        ["1y", "2y", "3y", "5y"],
        index=1,
        help="How far back to pull historical data."
    )

    st.divider()
    st.subheader("Optimization Parameters")

    target_return = st.slider(
        "Target Annual Return (%)",
        min_value=1, max_value=50, value=12, step=1
    ) / 100.0   # convert to decimal

    max_weight = st.slider(
        "Max Weight per Stock (%)",
        min_value=10, max_value=100, value=40, step=5
    ) / 100.0

    transaction_cost = st.slider(
        "Transaction Cost (%)",
        min_value=0.0, max_value=2.0, value=0.7, step=0.1
    ) / 100.0

    risk_free_rate = st.slider(
        "Risk-Free Rate (%)",
        min_value=0.0, max_value=10.0, value=5.0, step=0.5
    ) / 100.0

    run_button = st.button("🚀 Run Optimization", use_container_width=True, type="primary")


# ────────────────────────────────────────────────
# MAIN CONTENT
# ────────────────────────────────────────────────
st.markdown("## 📈 AlphaEdge")
st.caption("Achieving Investment Alpha through Multi-Constraint Mean-Variance Portfolio Optimization")
st.divider()

# Show intro when not yet run
if not run_button:
    st.markdown("""
    ### How it works
    
    AlphaEdge implements the portfolio optimization model from the research paper:
    
    > *"A Study on Multi-Constraint Portfolio Optimization Based on Lagrange Multiplier Method"*  
    > — Mengrui Bao, Cangzhou Normal University (2025)
    
    **The core idea:**
    - Start with Markowitz's classical Mean-Variance (MV) model
    - Add real-world constraints: budget, min return, max single-stock weight, transaction costs
    - Solve using the **Lagrange Multiplier Method** from your LAO course
    - Compare performance against the classical baseline
    
    **To get started:**  
    1. Choose a stock preset or enter your own tickers in the sidebar  
    2. Adjust optimization parameters  
    3. Click **Run Optimization**
    """)
    st.stop()


# ────────────────────────────────────────────────
# DATA LOADING
# ────────────────────────────────────────────────
tickers = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]

with st.spinner("Fetching stock data from Yahoo Finance..."):
    prices = fetch_stock_data(tickers, period=period)

if prices.empty or prices.shape[1] < 2:
    st.error("Could not load data. Please check ticker symbols and try again.")
    st.stop()

# Update tickers to only those that loaded successfully
loaded_tickers = list(prices.columns)
if len(loaded_tickers) < len(tickers):
    failed = set(tickers) - set(loaded_tickers)
    st.warning(f"Could not load data for: {', '.join(failed)}. Proceeding with the rest.")

returns = compute_returns(prices)
train_returns, test_returns = train_test_split_returns(returns)

mu, cov, loaded_tickers = get_stats(train_returns)
n_assets = len(loaded_tickers)

# ────────────────────────────────────────────────
# OPTIMIZATION
# ────────────────────────────────────────────────
with st.spinner("Running optimization..."):
    # Classical MV (baseline)
    w_classical, ret_c, risk_c = classical_mv(mu, cov, target_return)

    # Constrained MV (AlphaEdge)
    w_constrained, ret_g, risk_g = constrained_mv(
        mu, cov, target_return,
        max_weight=max_weight,
        transaction_cost=transaction_cost,
    )

    # Efficient frontiers for both models
    risks_c_front, rets_c_front, _ = compute_efficient_frontier(mu, cov, model="classical")
    risks_g_front, rets_g_front, _ = compute_efficient_frontier(
        mu, cov, model="constrained",
        max_weight=max_weight, transaction_cost=transaction_cost
    )

# Check if optimization succeeded
if w_classical is None:
    st.error("Classical MV optimization failed — try a lower target return.")
    st.stop()

if w_constrained is None:
    st.error("Constrained MV optimization failed — try a lower target return or higher max weight.")
    st.stop()

# ────────────────────────────────────────────────
# TEST PERIOD PERFORMANCE
# ────────────────────────────────────────────────
test_arr = test_returns[loaded_tickers].values
test_dates = test_returns.index

daily_c, cum_c = compute_cumulative_returns(w_classical,    test_arr)
daily_g, cum_g = compute_cumulative_returns(w_constrained,  test_arr)

sharpe_c = compute_sharpe_ratio(daily_c, risk_free_rate)
sharpe_g = compute_sharpe_ratio(daily_g, risk_free_rate)
mdd_c    = compute_max_drawdown(pd.Series(cum_c + 1))
mdd_g    = compute_max_drawdown(pd.Series(cum_g + 1))

metrics = {
    "sharpe_c": sharpe_c,  "sharpe_g": sharpe_g,
    "cum_c":    cum_c[-1], "cum_g":    cum_g[-1],
    "mdd_c":    mdd_c,     "mdd_g":    mdd_g,
}

# ────────────────────────────────────────────────
# DASHBOARD — KPI CARDS
# ────────────────────────────────────────────────
st.subheader("Optimization Results")

col1, col2, col3, col4, col5, col6 = st.columns(6)

col1.metric(
    "Expected Return (Classical)",
    f"{ret_c*100:.2f}%",
)
col2.metric(
    "Expected Return (Constrained)",
    f"{ret_g*100:.2f}%",
    delta=f"{(ret_g-ret_c)*100:.2f}%",
)
col3.metric(
    "Risk (Classical)",
    f"{risk_c*100:.2f}%",
)
col4.metric(
    "Risk (Constrained)",
    f"{risk_g*100:.2f}%",
    delta=f"{(risk_g-risk_c)*100:.2f}%",
    delta_color="inverse",
)
col5.metric(
    "Sharpe (Classical)",
    f"{sharpe_c:.3f}",
)
col6.metric(
    "Sharpe (Constrained)",
    f"{sharpe_g:.3f}",
    delta=f"{sharpe_g - sharpe_c:.3f}",
)

st.divider()

# ────────────────────────────────────────────────
# TABS
# ────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Efficient Frontier",
    "⚖️ Portfolio Weights",
    "📈 Performance",
    "🔥 Correlation",
    "📋 Summary",
])

# ── Tab 1: Efficient Frontier ──
with tab1:
    st.markdown("#### Efficient Frontier")
    st.caption(
        "Each point on the curve is a portfolio. "
        "The constrained model's curve (green) sits higher — "
        "achieving better returns at the same risk level."
    )
    fig = plot_efficient_frontier(
        risks_c_front, rets_c_front,
        risks_g_front, rets_g_front,
        opt_classical=(risk_c, ret_c),
        opt_generalized=(risk_g, ret_g),
    )
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 2: Portfolio Weights ──
with tab2:
    st.markdown("#### Optimal Portfolio Weights")
    st.caption("How much capital is allocated to each stock in the optimal portfolio.")
    
    col_a, col_b = st.columns(2)
    with col_a:
        fig_wc = plot_weights(w_classical, loaded_tickers, "Classical MV Weights")
        st.plotly_chart(fig_wc, use_container_width=True)
    with col_b:
        fig_wg = plot_weights(w_constrained, loaded_tickers, "Constrained MV Weights")
        st.plotly_chart(fig_wg, use_container_width=True)

    # Weight comparison table
    st.markdown("#### Weight Comparison Table")
    df_weights = pd.DataFrame({
        "Stock": loaded_tickers,
        "Classical MV (%)":   np.round(w_classical    * 100, 2),
        "Constrained MV (%)": np.round(w_constrained  * 100, 2),
    }).set_index("Stock").sort_values("Constrained MV (%)", ascending=False)
    st.dataframe(df_weights, use_container_width=True)


# ── Tab 3: Performance ──
with tab3:
    st.markdown("#### Cumulative Returns (Test Period)")
    st.caption("Compounded portfolio growth over time on unseen test data.")
    fig_cum = plot_cumulative_returns(cum_c, cum_g, test_dates)
    st.plotly_chart(fig_cum, use_container_width=True)

    st.markdown("#### Daily Returns Comparison")
    fig_daily = plot_daily_returns(daily_c, daily_g, test_dates)
    st.plotly_chart(fig_daily, use_container_width=True)

    st.markdown("#### Performance Metrics Comparison")
    fig_metrics = plot_risk_return_comparison(metrics)
    st.plotly_chart(fig_metrics, use_container_width=True)


# ── Tab 4: Correlation Heatmap ──
with tab4:
    st.markdown("#### Asset Correlation Matrix")
    st.caption(
        "Lower correlation between stocks = better diversification. "
        "Red = positively correlated (move together). "
        "Blue = negatively correlated (move opposite)."
    )
    fig_heat = plot_covariance_heatmap(cov, loaded_tickers)
    st.plotly_chart(fig_heat, use_container_width=True)


# ── Tab 5: Summary ──
with tab5:
    st.markdown("#### Optimization Summary Report")

    # Build summary table
    summary_data = {
        "Metric": [
            "Expected Return",
            "Portfolio Risk (Std Dev)",
            "Sharpe Ratio",
            "Cumulative Return (Test Period)",
            "Max Drawdown (Test Period)",
            "Number of Stocks Selected",
        ],
        "Classical MV": [
            f"{ret_c*100:.2f}%",
            f"{risk_c*100:.2f}%",
            f"{sharpe_c:.4f}",
            f"{cum_c[-1]*100:.2f}%",
            f"{mdd_c*100:.2f}%",
            str(int(np.sum(w_classical > 0.001))),
        ],
        "Constrained MV (AlphaEdge)": [
            f"{ret_g*100:.2f}%",
            f"{risk_g*100:.2f}%",
            f"{sharpe_g:.4f}",
            f"{cum_g[-1]*100:.2f}%",
            f"{mdd_g*100:.2f}%",
            str(int(np.sum(w_constrained > 0.001))),
        ],
    }
    st.table(pd.DataFrame(summary_data).set_index("Metric"))

    st.divider()
    st.markdown("#### Constraints Applied (Constrained MV Model)")
    st.markdown(f"""
    | Constraint | Value |
    |---|---|
    | Target Annual Return | {target_return*100:.1f}% |
    | Max Weight per Stock | {max_weight*100:.0f}% |
    | Transaction Cost | {transaction_cost*100:.1f}% |
    | Risk-Free Rate | {risk_free_rate*100:.1f}% |
    | No Short Selling | ✅ Enforced |
    | Budget = 100% | ✅ Enforced |
    """)

    st.divider()
    st.markdown("#### About AlphaEdge")
    st.info(
        "**Reference Paper:** Mengrui Bao (2025). "
        "\"A Study on Multi-Constraint Portfolio Optimization Based on Lagrange Multiplier Method "
        "in Financial Market Risk Management Framework.\" "
        "International Journal for Housing Science and Its Applications, Vol. 46, Issue 3, pp. 1188–1201.\n\n"
        "**LAO Mini Project** — Saanj Patil · Dhwani Singhal · Prathamesh Patil | Division A, Batch 3"
    )
