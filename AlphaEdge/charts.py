# charts.py
# All chart/visualization functions for AlphaEdge
# Uses Plotly for interactive, modern-looking charts

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ── Colour palette (consistent across all charts) ──
BLUE       = "#4F8EF7"
GREEN      = "#2ECC71"
RED        = "#E74C3C"
ORANGE     = "#F39C12"
PURPLE     = "#9B59B6"
DARK_BG    = "#0F1117"
CARD_BG    = "#1E2130"
TEXT_COLOR = "#E0E0E0"

CHART_LAYOUT = dict(
    paper_bgcolor=CARD_BG,
    plot_bgcolor=CARD_BG,
    font=dict(color=TEXT_COLOR, family="Inter, sans-serif"),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor="rgba(255,255,255,0.1)"),
)


def plot_efficient_frontier(
    risks_c, returns_c,       # classical MV frontier
    risks_g, returns_g,       # constrained (generalized) MV frontier
    opt_classical=None,       # (risk, return) tuple for optimal classical point
    opt_generalized=None      # (risk, return) tuple for optimal constrained point
):
    """
    Efficient Frontier Chart.
    Shows the trade-off between risk (x-axis) and return (y-axis).
    The constrained model's frontier sits higher = better returns at same risk.
    """
    fig = go.Figure()

    # Classical MV frontier (dashed blue)
    fig.add_trace(go.Scatter(
        x=risks_c, y=returns_c,
        mode="lines",
        name="Classical MV Frontier",
        line=dict(color=BLUE, width=2, dash="dash"),
    ))

    # Constrained MV frontier (solid green)
    fig.add_trace(go.Scatter(
        x=risks_g, y=returns_g,
        mode="lines",
        name="Constrained MV Frontier",
        line=dict(color=GREEN, width=2.5),
    ))

    # Mark the optimal points if provided
    if opt_classical:
        fig.add_trace(go.Scatter(
            x=[opt_classical[0]], y=[opt_classical[1]],
            mode="markers",
            name="Optimal (Classical)",
            marker=dict(color=BLUE, size=12, symbol="star"),
        ))

    if opt_generalized:
        fig.add_trace(go.Scatter(
            x=[opt_generalized[0]], y=[opt_generalized[1]],
            mode="markers",
            name="Optimal (Constrained)",
            marker=dict(color=GREEN, size=14, symbol="star"),
        ))

    fig.update_layout(
        **CHART_LAYOUT,
        title="Efficient Frontier — Risk vs Return",
        xaxis_title="Portfolio Risk (Std Dev)",
        yaxis_title="Expected Annual Return",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_weights(weights: np.ndarray, tickers: list, title: str = "Portfolio Weights"):
    """
    Bar chart showing how capital is distributed across stocks.
    Larger bar = more money invested in that stock.
    """
    # Sort by weight descending for readability
    sorted_pairs = sorted(zip(tickers, weights), key=lambda x: x[1], reverse=True)
    sorted_tickers = [p[0] for p in sorted_pairs]
    sorted_weights = [p[1] for p in sorted_pairs]

    colors = [GREEN if w > 0.1 else BLUE for w in sorted_weights]

    fig = go.Figure(go.Bar(
        x=sorted_tickers,
        y=[w * 100 for w in sorted_weights],   # show as percentages
        marker_color=colors,
        text=[f"{w*100:.1f}%" for w in sorted_weights],
        textposition="outside",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title=title,
        xaxis_title="Stock",
        yaxis_title="Weight (%)",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", range=[0, max(sorted_weights)*130]),
    )
    return fig


def plot_cumulative_returns(cum_classical, cum_constrained, dates):
    """
    Line chart comparing cumulative returns of both models over the test period.
    Shows which model grew your money more over time.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=dates,
        y=cum_classical * 100,
        mode="lines",
        name="Classical MV",
        line=dict(color=BLUE, width=2, dash="dash"),
        fill="tozeroy",
        fillcolor="rgba(79,142,247,0.05)",
    ))

    fig.add_trace(go.Scatter(
        x=dates,
        y=cum_constrained * 100,
        mode="lines",
        name="Constrained MV (AlphaEdge)",
        line=dict(color=GREEN, width=2.5),
        fill="tozeroy",
        fillcolor="rgba(46,204,113,0.07)",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title="Cumulative Returns — Test Period",
        xaxis_title="Date",
        yaxis_title="Cumulative Return (%)",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_covariance_heatmap(cov: np.ndarray, tickers: list):
    """
    Heatmap of the covariance matrix.
    Dark = low correlation, Bright = high correlation.
    Helps see which stocks move together (bad for diversification).
    """
    # Convert covariance to correlation for easier reading
    std = np.sqrt(np.diag(cov))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1, 1)

    fig = go.Figure(go.Heatmap(
        z=corr,
        x=tickers,
        y=tickers,
        colorscale="RdBu_r",
        zmid=0,
        text=np.round(corr, 2),
        texttemplate="%{text}",
        colorbar=dict(title="Correlation"),
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title="Asset Correlation Matrix",
        xaxis=dict(side="bottom"),
    )
    return fig


def plot_daily_returns(daily_classical, daily_constrained, dates):
    """
    Daily return comparison between the two models.
    Shows volatility — how much returns bounce around day to day.
    """
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=dates,
        y=daily_classical * 100,
        name="Classical MV",
        marker_color=BLUE,
        opacity=0.6,
    ))

    fig.add_trace(go.Bar(
        x=dates,
        y=daily_constrained * 100,
        name="Constrained MV",
        marker_color=GREEN,
        opacity=0.8,
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title="Daily Portfolio Returns — Test Period",
        xaxis_title="Date",
        yaxis_title="Daily Return (%)",
        barmode="overlay",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig


def plot_risk_return_comparison(metrics: dict):
    """
    Side-by-side comparison bar chart for key metrics:
    Sharpe Ratio, Max Drawdown, Cumulative Return.
    """
    metric_names  = ["Sharpe Ratio", "Cumulative Return (%)", "Max Drawdown (%)"]
    classical_vals    = [
        metrics["sharpe_c"],
        metrics["cum_c"] * 100,
        metrics["mdd_c"] * 100,
    ]
    constrained_vals  = [
        metrics["sharpe_g"],
        metrics["cum_g"] * 100,
        metrics["mdd_g"] * 100,
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        name="Classical MV",
        x=metric_names,
        y=classical_vals,
        marker_color=BLUE,
        text=[f"{v:.3f}" for v in classical_vals],
        textposition="outside",
    ))

    fig.add_trace(go.Bar(
        name="Constrained MV (AlphaEdge)",
        x=metric_names,
        y=constrained_vals,
        marker_color=GREEN,
        text=[f"{v:.3f}" for v in constrained_vals],
        textposition="outside",
    ))

    fig.update_layout(
        **CHART_LAYOUT,
        title="Model Performance Comparison",
        barmode="group",
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    return fig
