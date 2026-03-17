"""
Streamlit dashboard for the Statistical Arbitrage Engine.

Run with: streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

from src.data.fetcher import fetch_prices
from src.strategy.cointegration import find_cointegrated_pairs
from src.strategy.kalman_filter import kalman_batch
from src.strategy.signals import generate_signals, SignalConfig
from src.risk.position_sizing import compute_risk_metrics
from src.execution.backtester import BacktestEngine, BacktestConfig


# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StatArb Engine",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .metric-card {
        background: #0e1117;
        border: 1px solid #262730;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .stMetric label { font-size: 13px !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚡ StatArb Engine")
    st.markdown("---")

    demo_tickers = [
        "XOM", "CVX", "COP", "SLB",   # Energy
        "JPM", "GS", "MS", "C",        # Financials
        "AAPL", "MSFT", "GOOGL", "META",  # Tech
        "KO", "PEP", "MCD", "YUM",     # Consumer
    ]

    start_date = st.date_input("Start date", value=pd.to_datetime("2021-01-01"))
    end_date   = st.date_input("End date",   value=pd.to_datetime("2024-01-01"))

    st.markdown("**Strategy params**")
    entry_z    = st.slider("Entry Z-score",     1.0, 3.5, 2.0, 0.1)
    exit_z     = st.slider("Exit Z-score",      0.0, 1.5, 0.5, 0.1)
    stop_z     = st.slider("Stop-loss Z-score", 2.5, 5.0, 3.5, 0.1)
    max_hold   = st.slider("Max holding days",  5,   60,  30)

    st.markdown("**Risk params**")
    dollar_leg = st.number_input("$ per leg", 10_000, 200_000, 50_000, 10_000)
    commission = st.slider("Commission (bps)", 0, 20, 5)
    slippage   = st.slider("Slippage (bps)",   0, 10, 2)

    run_btn = st.button("🚀 Run Backtest", use_container_width=True, type="primary")


# ── Cache expensive computations ─────────────────────────────────────────────
@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    return fetch_prices(tickers, start=str(start), end=str(end))

@st.cache_data(ttl=3600)
def get_pairs(prices_json, max_pairs=8):
    prices = pd.read_json(prices_json)
    prices.index = pd.to_datetime(prices.index)
    return find_cointegrated_pairs(prices, max_pairs=max_pairs)


# ── Main ──────────────────────────────────────────────────────────────────────
st.title("Statistical Arbitrage Engine")
st.caption("Kalman filter hedge ratio · Engle-Granger + Johansen cointegration · Fractional Kelly sizing")

if not run_btn:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Step 1**: Configure parameters in the sidebar")
    with col2:
        st.info("**Step 2**: Click 'Run Backtest' to find pairs and simulate trading")
    with col3:
        st.info("**Step 3**: Analyse equity curve, pairs, and risk metrics")

    st.markdown("---")
    st.subheader("How it works")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown("**🔍 Pair Scanning**\nEngle-Granger + Johansen dual cointegration tests on 16 liquid stocks")
    c2.markdown("**📐 Kalman Filter**\nDynamic hedge ratio updated every bar — adapts to regime shifts")
    c3.markdown("**⚡ Signal Engine**\nZ-score entry/exit with stop-loss and timeout rules")
    c4.markdown("**🛡️ Risk Layer**\nFractional Kelly sizing, VaR/CVaR, drawdown kill switch")

else:
    # ── Run pipeline ───────────────────────────────────────────────────────
    with st.spinner("Fetching price data..."):
        prices = get_data(demo_tickers, start_date, end_date)

    with st.spinner("Running cointegration tests..."):
        pairs = get_pairs(prices.to_json(), max_pairs=8)

    if not pairs:
        st.error("No cointegrated pairs found. Try widening the date range.")
        st.stop()

    with st.spinner("Running Kalman filters + backtest..."):
        sig_config = SignalConfig(entry_z, exit_z, stop_z, max_hold)
        all_signals = {}
        kf_data = {}

        for pair in pairs:
            if pair.ticker_a not in prices.columns or pair.ticker_b not in prices.columns:
                continue
            kf = kalman_batch(prices, pair.ticker_a, pair.ticker_b)
            kf_data[(pair.ticker_a, pair.ticker_b)] = kf
            sigs = generate_signals(kf["spread"], kf["beta"], pair.ticker_a, pair.ticker_b, sig_config)
            if sigs:
                all_signals[(pair.ticker_a, pair.ticker_b)] = sigs

        bt = BacktestEngine(BacktestConfig(commission, slippage, 1_000_000, dollar_leg))
        equity = bt.run(prices, all_signals)
        stats  = bt.performance_stats(equity)
        trades = bt.trade_summary()

    # ── KPI Row ────────────────────────────────────────────────────────────
    st.subheader("Performance summary")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Annual Return",    f"{stats.get('annual_return', 0):.1%}")
    m2.metric("Sharpe Ratio",     f"{stats.get('sharpe_ratio', 0):.2f}")
    m3.metric("Max Drawdown",     f"{stats.get('max_drawdown', 0):.1%}")
    m4.metric("Win Rate",         f"{stats.get('win_rate', 0):.1%}")
    m5.metric("Total Trades",     f"{stats.get('total_trades', 0)}")
    m6.metric("Avg Hold (days)",  f"{stats.get('avg_holding_days', 0):.1f}")

    # ── Equity curve ───────────────────────────────────────────────────────
    st.markdown("---")
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.subheader("Equity curve")

        # Compute % return from starting capital for a cleaner y-axis
        pct_return = (equity["equity"] / equity["equity"].iloc[0] - 1) * 100

        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            row_heights=[0.65, 0.35], vertical_spacing=0.04,
            subplot_titles=["Portfolio return (%)", "Daily P&L ($)"]
        )

        # Top: cumulative % return (much more readable than raw $ that barely moves)
        fig.add_trace(go.Scatter(
            x=equity.index, y=pct_return,
            line=dict(color="#00d4b4", width=2),
            name="Return %",
            fill="tozeroy",
            fillcolor="rgba(0,212,180,0.08)"
        ), row=1, col=1)

        # Add zero line reference
        fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,0.2)", row=1, col=1)

        # Bottom: daily P&L bars with independent scale
        colors = np.where(equity["daily_pnl"] >= 0, "#00d4b4", "#ff4b4b")
        fig.add_trace(go.Bar(
            x=equity.index, y=equity["daily_pnl"],
            name="Daily P&L",
            marker_color=colors,
            marker_line_width=0,
        ), row=2, col=1)

        fig.update_layout(
            height=420, showlegend=False,
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font=dict(color="#fafafa"),
            yaxis=dict(
                ticksuffix="%",
                gridcolor="#1e2130",
                zeroline=False,
                autorange=True,
            ),
            yaxis2=dict(
                tickprefix="$",
                gridcolor="#1e2130",
                autorange=True,
                zeroline=True,
                zerolinecolor="rgba(255,255,255,0.15)",
            ),
            xaxis=dict(gridcolor="#1e2130", showticklabels=False),
            xaxis2=dict(gridcolor="#1e2130"),
            margin=dict(t=30, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Drawdown")
        fig_dd = go.Figure(go.Scatter(
            x=equity.index, y=equity["drawdown"] * 100,
            fill="tozeroy", fillcolor="rgba(255,75,75,0.2)",
            line=dict(color="#ff4b4b", width=1.5),
        ))
        fig_dd.update_layout(
            height=200, showlegend=False,
            plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
            font=dict(color="#fafafa"),
            yaxis=dict(ticksuffix="%", gridcolor="#1e2130"),
            xaxis=dict(gridcolor="#1e2130"),
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_dd, use_container_width=True)

        st.subheader("Trade outcomes")
        if not trades.empty:
            win = (trades["gross_pnl"] > 0).sum()
            loss = (trades["gross_pnl"] <= 0).sum()
            fig_pie = go.Figure(go.Pie(
                labels=["Win", "Loss"],
                values=[win, loss],
                marker=dict(colors=["#00d4b4", "#ff4b4b"]),
                hole=0.5,
            ))
            fig_pie.update_layout(
                height=180, showlegend=True,
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font=dict(color="#fafafa"),
                margin=dict(t=0, b=0),
            )
            st.plotly_chart(fig_pie, use_container_width=True)

    # ── Pair details ───────────────────────────────────────────────────────
    st.markdown("---")
    st.subheader("Cointegrated pairs")

    pair_tab, spread_tab, trade_tab = st.tabs(["Pair stats", "Spread viewer", "Trade log"])

    with pair_tab:
        pair_data = []
        for p in pairs:
            pair_data.append({
                "Pair": f"{p.ticker_a} / {p.ticker_b}",
                "EG p-val": f"{p.pvalue_eg:.4f}",
                "Johansen p": f"{p.pvalue_johansen:.4f}",
                "Half-life": f"{p.half_life:.1f}d",
                "Correlation": f"{p.correlation:.3f}",
                "Score": f"{p.score:.2f}",
            })
        st.dataframe(pd.DataFrame(pair_data), use_container_width=True)

    with spread_tab:
        pair_options = [f"{p.ticker_a} / {p.ticker_b}" for p in pairs]
        selected = st.selectbox("Select pair", pair_options)
        a, b = selected.split(" / ")

        if (a, b) in kf_data:
            kf = kf_data[(a, b)]
            rolling_mean = kf["spread"].rolling(30).mean()
            rolling_std  = kf["spread"].rolling(30).std()
            zscore = (kf["spread"] - rolling_mean) / rolling_std.replace(0, np.nan)

            fig_sp = make_subplots(rows=2, cols=1, shared_xaxes=True,
                                   row_heights=[0.5, 0.5], vertical_spacing=0.05,
                                   subplot_titles=["Spread (Kalman)", "Z-Score"])

            fig_sp.add_trace(go.Scatter(x=kf.index, y=kf["spread"],
                                        line=dict(color="#a78bfa", width=1.5), name="Spread"), row=1, col=1)
            fig_sp.add_trace(go.Scatter(x=kf.index, y=rolling_mean,
                                        line=dict(color="#fbbf24", width=1, dash="dash"), name="Mean"), row=1, col=1)

            fig_sp.add_trace(go.Scatter(x=zscore.index, y=zscore,
                                        line=dict(color="#60a5fa", width=1.5), name="Z-Score"), row=2, col=1)

            for level, color in [(entry_z, "rgba(0,212,180,0.3)"), (-entry_z, "rgba(0,212,180,0.3)"),
                                  (stop_z, "rgba(255,75,75,0.2)"), (-stop_z, "rgba(255,75,75,0.2)")]:
                fig_sp.add_hline(y=level, line_dash="dot", line_color=color, row=2, col=1)

            fig_sp.update_layout(
                height=400, showlegend=True,
                plot_bgcolor="#0e1117", paper_bgcolor="#0e1117",
                font=dict(color="#fafafa"),
                yaxis=dict(gridcolor="#1e2130"), yaxis2=dict(gridcolor="#1e2130"),
                xaxis2=dict(gridcolor="#1e2130"),
            )
            st.plotly_chart(fig_sp, use_container_width=True)

    with trade_tab:
        if not trades.empty:
            styled = trades.copy()
            styled["gross_pnl"] = styled["gross_pnl"].map("${:,.0f}".format)
            st.dataframe(styled, use_container_width=True)
        else:
            st.info("No completed trades in this period.")
