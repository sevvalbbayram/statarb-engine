"""
Risk management module.

Implements:
- Fractional Kelly criterion for position sizing
- Historical and parametric VaR / CVaR
- Real-time drawdown monitoring with kill switch
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats
from loguru import logger


@dataclass
class RiskMetrics:
    var_95: float
    var_99: float
    cvar_95: float
    cvar_99: float
    sharpe: float
    max_drawdown: float
    calmar: float
    daily_vol: float
    ann_return: float


class PositionSizer:
    """
    Fractional Kelly criterion for optimal position sizing.

    Full Kelly is too aggressive in practice — we use a fraction (typically 25%).
    This is equivalent to maximizing E[log(W)] with a safety margin.
    """

    def __init__(
        self,
        kelly_fraction: float = 0.25,
        max_position_pct: float = 0.05,
        capital: float = 1_000_000,
    ):
        self.kelly_fraction = kelly_fraction
        self.max_position_pct = max_position_pct
        self.capital = capital

    def kelly_size(
        self,
        win_prob: float,
        avg_win: float,
        avg_loss: float,
    ) -> float:
        """
        Kelly fraction: f = (p * b - q) / b
        where p = win prob, q = 1-p, b = avg_win / avg_loss

        Returns fraction of capital to bet.
        """
        if avg_loss == 0:
            return 0.0
        b = avg_win / abs(avg_loss)
        q = 1 - win_prob
        kelly = (win_prob * b - q) / b
        kelly = max(0.0, kelly)  # Never go negative
        fractional_kelly = self.kelly_fraction * kelly
        return min(fractional_kelly, self.max_position_pct)

    def size_from_zscore(
        self,
        zscore: float,
        entry_zscore: float = 2.0,
        spread_vol: float = 0.01,
        historical_win_rate: float = 0.60,
        historical_avg_win: float = 0.015,
        historical_avg_loss: float = 0.008,
    ) -> dict[str, float]:
        """
        Size a pairs trade based on signal strength and historical stats.

        Returns dollar amounts for each leg.
        """
        kelly_pct = self.kelly_size(
            historical_win_rate, historical_avg_win, historical_avg_loss
        )

        # Scale up slightly for higher-conviction signals
        conviction_scale = min(abs(zscore) / entry_zscore, 2.0)
        adjusted_pct = min(kelly_pct * conviction_scale, self.max_position_pct)

        dollar_per_leg = self.capital * adjusted_pct
        return {
            "dollar_per_leg": dollar_per_leg,
            "pct_of_capital": adjusted_pct,
            "kelly_fraction": kelly_pct,
        }


def compute_var(
    returns: pd.Series,
    confidence: float = 0.99,
    method: str = "historical",
) -> tuple[float, float]:
    """
    Compute Value-at-Risk and Conditional VaR (Expected Shortfall).

    Args:
        returns: Daily P&L returns
        confidence: Confidence level (0.95 or 0.99)
        method: 'historical' or 'parametric'

    Returns:
        (VaR, CVaR) — both expressed as positive loss values
    """
    clean = returns.dropna()
    if len(clean) < 30:
        return np.nan, np.nan

    if method == "historical":
        alpha = 1 - confidence
        var = float(-np.percentile(clean, alpha * 100))
        cvar = float(-clean[clean <= -var].mean())
    else:
        # Parametric (normal distribution assumption)
        mu = clean.mean()
        sigma = clean.std()
        z = stats.norm.ppf(1 - confidence)
        var = float(-(mu + z * sigma))
        # CVaR for normal: E[X | X < VaR]
        phi = stats.norm.pdf(z)
        cvar = float(-(mu - sigma * phi / (1 - confidence)))

    return var, cvar


def compute_risk_metrics(
    returns: pd.Series,
    risk_free_rate: float = 0.05,
) -> RiskMetrics:
    """Compute comprehensive risk metrics from return series."""
    clean = returns.dropna()
    if len(clean) < 10:
        raise ValueError("Need at least 10 returns to compute metrics")

    ann_return = float((1 + clean.mean()) ** 252 - 1)
    daily_vol = float(clean.std())
    ann_vol = daily_vol * np.sqrt(252)

    excess_return = ann_return - risk_free_rate
    sharpe = excess_return / ann_vol if ann_vol > 0 else 0.0

    # Max drawdown
    cum = (1 + clean).cumprod()
    rolling_max = cum.cummax()
    drawdowns = (cum - rolling_max) / rolling_max
    max_dd = float(drawdowns.min())

    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0.0

    var95, cvar95 = compute_var(clean, 0.95)
    var99, cvar99 = compute_var(clean, 0.99)

    return RiskMetrics(
        var_95=var95,
        var_99=var99,
        cvar_95=cvar95,
        cvar_99=cvar99,
        sharpe=sharpe,
        max_drawdown=max_dd,
        calmar=calmar,
        daily_vol=daily_vol,
        ann_return=ann_return,
    )


class RiskMonitor:
    """
    Real-time risk monitoring with automated kill switches.
    Runs per tick during live trading.
    """

    def __init__(
        self,
        max_drawdown_pct: float = 0.15,
        daily_loss_limit_pct: float = 0.03,
        max_gross_exposure: float = 1.5,
        max_net_exposure: float = 0.20,
        initial_capital: float = 1_000_000,
    ):
        self.max_dd = max_drawdown_pct
        self.daily_loss_limit = daily_loss_limit_pct
        self.max_gross = max_gross_exposure
        self.max_net = max_net_exposure
        self.capital = initial_capital

        self.peak_value = initial_capital
        self.daily_start_value = initial_capital
        self._killed = False

    def update(self, portfolio_value: float, gross_exposure: float, net_exposure: float) -> dict[str, bool]:
        """
        Check all risk limits. Returns dict of triggered limits.

        If any limit is triggered, sets self._killed = True.
        """
        self.peak_value = max(self.peak_value, portfolio_value)
        limits = {}

        # Drawdown
        current_dd = (portfolio_value - self.peak_value) / self.peak_value
        limits["max_drawdown"] = current_dd < -self.max_dd

        # Daily loss
        daily_pnl_pct = (portfolio_value - self.daily_start_value) / self.daily_start_value
        limits["daily_loss"] = daily_pnl_pct < -self.daily_loss_limit

        # Exposure
        limits["gross_exposure"] = gross_exposure > self.max_gross
        limits["net_exposure"] = abs(net_exposure) > self.max_net

        if any(limits.values()):
            triggered = [k for k, v in limits.items() if v]
            logger.warning(f"RISK LIMIT TRIGGERED: {triggered}")
            self._killed = True

        return limits

    def reset_daily(self, current_value: float):
        """Call at start of each trading day."""
        self.daily_start_value = current_value

    @property
    def is_killed(self) -> bool:
        return self._killed
