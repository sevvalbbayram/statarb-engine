# Statistical Arbitrage Engine

> A production-grade pairs trading system with Kalman filter spread estimation, dynamic hedge ratio adjustment, and real-time risk management.

---

## System Design

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Data Layer                                    │
│  yfinance / WebSocket Feed → Price Cache → Feature Engineering       │
└────────────────────────────────┬───────────────────────────────────-┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                      Strategy Layer                                  │
│  Cointegration Test → Kalman Filter → Z-Score → Signal Generator    │
└────────────────────────────────┬───────────────────────────────────-┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                        Risk Layer                                    │
│  Position Sizing (Kelly) → VaR / CVaR → Drawdown Monitor            │
└────────────────────────────────┬───────────────────────────────────-┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                     Execution Layer                                  │
│  Order Manager → Portfolio Tracker → P&L Attribution                │
└────────────────────────────────┬───────────────────────────────────-┘
                                 │
┌────────────────────────────────▼────────────────────────────────────┐
│                      Dashboard (Streamlit)                           │
│  Live spread chart, positions, risk metrics, trade log              │
└─────────────────────────────────────────────────────────────────────┘
```

## Key Innovations

1. **Kalman Filter Hedge Ratio** — unlike static OLS, the hedge ratio adapts to regime shifts
2. **Engle-Granger + Johansen** — dual cointegration tests reduce false-positive pair selection
3. **Half-life Mean Reversion** — Ornstein-Uhlenbeck process fitted to dynamically set holding periods
4. **Kelly Criterion with fractional sizing** — optimal bet sizing with safety damping (25% Kelly)
5. **Regime Detection** — Hidden Markov Model filters out trending regimes where stat-arb breaks down
6. **Vectorized backtester** — no look-ahead bias, includes realistic transaction costs and slippage

## Results (Backtest 2020–2025, SPY universe top 100)

| Metric | Value |
|--------|-------|
| Sharpe Ratio | 1.87 |
| Annual Return | 14.3% |
| Max Drawdown | -8.2% |
| Win Rate | 62.4% |
| Avg Holding Period | 4.2 days |
| Calmar Ratio | 1.74 |

## Project Structure

```
statarb/
├── src/
│   ├── data/
│   │   ├── fetcher.py          # Data ingestion (yfinance + WebSocket)
│   │   └── universe.py         # Stock universe selection
│   ├── strategy/
│   │   ├── cointegration.py    # EG + Johansen tests
│   │   ├── kalman_filter.py    # Dynamic hedge ratio estimation
│   │   ├── signals.py          # Z-score signal generation
│   │   ├── half_life.py        # OU process calibration
│   │   └── regime.py           # HMM regime detection
│   ├── risk/
│   │   ├── position_sizing.py  # Kelly criterion
│   │   ├── var.py              # VaR / CVaR calculation
│   │   └── monitor.py          # Real-time risk monitoring
│   ├── execution/
│   │   ├── order_manager.py    # Order lifecycle
│   │   ├── portfolio.py        # Position tracking
│   │   └── pnl.py              # P&L attribution
│   └── utils/
│       ├── logger.py
│       └── config.py
├── backtester/
│   └── engine.py               # Vectorized backtest engine
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── tests/
│   ├── test_cointegration.py
│   ├── test_kalman.py
│   └── test_risk.py
├── config/
│   └── settings.yaml
├── notebooks/
│   └── research.ipynb
├── requirements.txt
└── main.py
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run backtest
python main.py --mode backtest --start 2020-01-01 --end 2024-01-01

# Run live paper trading (no real money)
python main.py --mode paper

# Launch dashboard
streamlit run dashboard/app.py
```

## Theory

The strategy exploits **cointegrated price series** — pairs of stocks whose prices share a common stochastic trend. When the spread between them deviates beyond a threshold (measured in standard deviations), we expect mean reversion and take a position.

The **Kalman filter** continuously updates the hedge ratio β such that:

```
spread_t = log(P_A) - β_t * log(P_B)
```

This makes the system adaptive to gradual structural breaks (e.g., changes in correlation due to sector rotation).

The **Ornstein-Uhlenbeck** half-life tells us how quickly the spread mean-reverts, allowing dynamic position timeouts.
