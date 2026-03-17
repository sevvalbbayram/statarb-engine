"""
Kalman filter for dynamic hedge ratio estimation.

This is the core innovation of the system. A static OLS hedge ratio
is estimated once at the start of the holding period and doesn't adapt
to regime changes. The Kalman filter treats the hedge ratio as a latent
state that evolves over time, allowing continuous Bayesian updating.

State model:
    beta_t = beta_{t-1} + w_t         (hedge ratio random walk)
    y_t = beta_t * x_t + v_t          (observation equation)

Where:
    y_t = log price of asset A
    x_t = log price of asset B
    w_t ~ N(0, Q)   transition noise (how fast beta can change)
    v_t ~ N(0, R)   observation noise
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


class KalmanFilterHedge:
    """
    Online Kalman filter for dynamic hedge ratio estimation.

    Supports both batch processing (for backtesting) and
    sequential online updates (for live trading).
    """

    def __init__(
        self,
        transition_covariance: float = 1e-4,
        observation_covariance: float = 1e-2,
        initial_state_mean: float = 1.0,
        initial_state_covariance: float = 1.0,
    ):
        self.Q = transition_covariance      # State transition noise
        self.R = observation_covariance     # Observation noise
        self.mu = initial_state_mean        # Prior mean of beta
        self.P = initial_state_covariance   # Prior covariance of beta

        # History (for analysis / plotting)
        self.betas: list[float] = []
        self.spreads: list[float] = []
        self.variances: list[float] = []

    def update(self, log_price_a: float, log_price_b: float) -> tuple[float, float, float]:
        """
        Process a single observation and return updated hedge ratio.

        Args:
            log_price_a: Log price of asset A (the "y" in the regression)
            log_price_b: Log price of asset B (the "x" / regressor)

        Returns:
            (beta, spread, variance)
        """
        x = log_price_b  # Observation matrix is [x, 1]

        # ── Predict step ──────────────────────────────────────────────
        # State doesn't change (random walk), but uncertainty grows
        P_pred = self.P + self.Q

        # ── Update step (Kalman gain) ─────────────────────────────────
        # Innovation variance: Var(y_t - y_hat_t)
        S = x * P_pred * x + self.R

        # Kalman gain: how much to trust the new observation
        K = P_pred * x / S

        # Innovation: actual price vs. predicted using current beta
        y_hat = self.mu * x
        innovation = log_price_a - y_hat

        # Posterior mean and covariance
        self.mu = self.mu + K * innovation
        self.P = (1 - K * x) * P_pred

        spread = log_price_a - self.mu * log_price_b

        self.betas.append(self.mu)
        self.spreads.append(spread)
        self.variances.append(self.P)

        return self.mu, spread, self.P

    def process_series(
        self, log_price_a: pd.Series, log_price_b: pd.Series
    ) -> pd.DataFrame:
        """
        Process entire price series (for backtesting).

        Returns DataFrame with columns: beta, spread, variance
        """
        self.betas = []
        self.spreads = []
        self.variances = []

        for pa, pb in zip(log_price_a, log_price_b):
            self.update(float(pa), float(pb))

        return pd.DataFrame(
            {
                "beta": self.betas,
                "spread": self.spreads,
                "variance": self.variances,
            },
            index=log_price_a.index,
        )

    def zscore(self, window: int = 30) -> pd.Series:
        """
        Z-score of spread using rolling mean and std.
        More stable than standardizing to full-history mean.
        """
        spread = pd.Series(self.spreads)
        return (spread - spread.rolling(window).mean()) / spread.rolling(window).std()

    @property
    def current_beta(self) -> float:
        return self.mu

    @property
    def current_spread(self) -> float:
        return self.spreads[-1] if self.spreads else 0.0

    @property
    def uncertainty(self) -> float:
        """Current posterior variance of hedge ratio."""
        return self.P

    def reset(self):
        """Reset to prior (use when starting a new pair)."""
        self.betas = []
        self.spreads = []
        self.variances = []
        # Keep Q, R, initial params intact


def kalman_batch(
    prices: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    **kwargs,
) -> pd.DataFrame:
    """
    Convenience wrapper: run Kalman filter on a pair from a price dataframe.
    """
    log_a = np.log(prices[ticker_a])
    log_b = np.log(prices[ticker_b])

    kf = KalmanFilterHedge(**kwargs)
    result = kf.process_series(log_a, log_b)

    return result
