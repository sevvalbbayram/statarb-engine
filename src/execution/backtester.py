"""
Vectorized backtesting engine.

Design principles:
- No look-ahead bias: all decisions use data available at signal time
- Realistic transaction costs: commission + slippage per leg
- Simultaneous pair execution (no partial fills assumed)
- Per-pair and aggregate P&L attribution
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.strategy.signals import Signal


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: Optional[pd.Timestamp]
    ticker_a: str
    ticker_b: str
    direction: int              # +1 = long A/short B
    hedge_ratio: float
    entry_price_a: float
    entry_price_b: float
    exit_price_a: Optional[float]
    exit_price_b: Optional[float]
    dollar_size: float          # $ per leg
    exit_reason: str = ""

    @property
    def is_open(self) -> bool:
        return self.exit_date is None

    @property
    def gross_pnl(self) -> float:
        if self.is_open:
            return 0.0
        # Long leg P&L
        if self.direction == 1:
            pnl_a = (self.exit_price_a / self.entry_price_a - 1) * self.dollar_size
            pnl_b = (1 - self.exit_price_b / self.entry_price_b) * self.dollar_size * self.hedge_ratio
        else:
            pnl_a = (1 - self.exit_price_a / self.entry_price_a) * self.dollar_size
            pnl_b = (self.exit_price_b / self.entry_price_b - 1) * self.dollar_size * self.hedge_ratio
        return float(pnl_a + pnl_b)

    @property
    def holding_days(self) -> int:
        if self.exit_date is None:
            return 0
        return (self.exit_date - self.entry_date).days


@dataclass
class BacktestConfig:
    commission_bps: float = 5.0    # Per leg
    slippage_bps: float = 2.0      # Per leg
    initial_capital: float = 1_000_000.0
    dollar_per_leg: float = 50_000.0


class BacktestEngine:
    """
    Vectorized backtest engine for pairs trading strategies.
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()
        self.trades: list[Trade] = []
        self.equity_curve: list[dict] = []

    def run(
        self,
        prices: pd.DataFrame,
        all_signals: dict[tuple[str, str], list[Signal]],
    ) -> pd.DataFrame:
        """
        Run backtest across all pairs simultaneously.

        Args:
            prices: Full price dataframe
            all_signals: Dict mapping (ticker_a, ticker_b) → list of signals

        Returns:
            Equity curve DataFrame with daily metrics
        """
        capital = self.config.initial_capital
        cost_per_trade_bps = (self.config.commission_bps + self.config.slippage_bps) * 2  # 2 legs
        cost_multiplier = cost_per_trade_bps / 10_000

        open_trades: dict[tuple[str, str], Trade] = {}
        daily_pnl: dict[pd.Timestamp, float] = {}

        # Build signal lookup: date → list of signals
        signal_by_date: dict[pd.Timestamp, list[Signal]] = {}
        for signals in all_signals.values():
            for sig in signals:
                signal_by_date.setdefault(sig.date, []).append(sig)

        for date in prices.index:
            date_pnl = 0.0

            # Process signals for today
            for sig in signal_by_date.get(date, []):
                pair_key = (sig.ticker_a, sig.ticker_b)

                if sig.ticker_a not in prices.columns or sig.ticker_b not in prices.columns:
                    continue

                pa = float(prices.loc[date, sig.ticker_a])
                pb = float(prices.loc[date, sig.ticker_b])

                if sig.direction != 0:
                    # Entry
                    if pair_key not in open_trades:
                        cost = self.config.dollar_per_leg * cost_multiplier * 2
                        date_pnl -= cost
                        open_trades[pair_key] = Trade(
                            entry_date=date,
                            exit_date=None,
                            ticker_a=sig.ticker_a,
                            ticker_b=sig.ticker_b,
                            direction=sig.direction,
                            hedge_ratio=sig.beta,
                            entry_price_a=pa,
                            entry_price_b=pb,
                            exit_price_a=None,
                            exit_price_b=None,
                            dollar_size=self.config.dollar_per_leg,
                        )

                elif sig.direction == 0 and pair_key in open_trades:
                    # Exit
                    trade = open_trades.pop(pair_key)
                    trade.exit_date = date
                    trade.exit_price_a = pa
                    trade.exit_price_b = pb
                    trade.exit_reason = sig.reason

                    gross = trade.gross_pnl
                    cost = self.config.dollar_per_leg * cost_multiplier * 2
                    net = gross - cost
                    date_pnl += net
                    self.trades.append(trade)

            daily_pnl[date] = date_pnl

        # Aggregate equity curve
        dates = sorted(daily_pnl.keys())
        pnl_series = pd.Series([daily_pnl[d] for d in dates], index=dates)
        equity = self.config.initial_capital + pnl_series.cumsum()

        cum_returns = pnl_series / self.config.initial_capital
        cum_equity = equity

        rolling_max = cum_equity.cummax()
        drawdown = (cum_equity - rolling_max) / rolling_max

        result = pd.DataFrame({
            "equity": cum_equity,
            "daily_pnl": pnl_series,
            "daily_return": cum_returns,
            "drawdown": drawdown,
        })

        logger.info(
            f"Backtest complete: {len(self.trades)} trades, "
            f"final equity ${float(cum_equity.iloc[-1]):,.0f}"
        )
        return result

    def trade_summary(self) -> pd.DataFrame:
        """Return per-trade summary DataFrame."""
        records = []
        for t in self.trades:
            records.append({
                "pair": f"{t.ticker_a}/{t.ticker_b}",
                "direction": "Long spread" if t.direction == 1 else "Short spread",
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "holding_days": t.holding_days,
                "gross_pnl": t.gross_pnl,
                "exit_reason": t.exit_reason,
            })
        return pd.DataFrame(records)

    def performance_stats(self, equity_curve: pd.DataFrame) -> dict:
        """Compute Sharpe, Calmar, win rate, and other metrics."""
        ret = equity_curve["daily_return"].dropna()
        if len(ret) == 0:
            return {}

        ann_ret = (1 + ret.mean()) ** 252 - 1
        ann_vol = ret.std() * np.sqrt(252)
        sharpe = (ann_ret - 0.05) / ann_vol if ann_vol > 0 else 0.0
        max_dd = float(equity_curve["drawdown"].min())
        calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0.0

        closed = [t for t in self.trades if not t.is_open]
        wins = [t for t in closed if t.gross_pnl > 0]
        win_rate = len(wins) / len(closed) if closed else 0.0
        avg_hold = np.mean([t.holding_days for t in closed]) if closed else 0.0

        return {
            "total_trades": len(closed),
            "win_rate": win_rate,
            "sharpe_ratio": sharpe,
            "annual_return": ann_ret,
            "annual_vol": ann_vol,
            "max_drawdown": max_dd,
            "calmar_ratio": calmar,
            "avg_holding_days": avg_hold,
        }
