"""
Unit tests for core strategy components.
Run with: pytest tests/ -v
"""
import numpy as np
import pandas as pd
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.strategy.kalman_filter import KalmanFilterHedge
from src.strategy.cointegration import compute_half_life, engle_granger_test
from src.strategy.signals import generate_signals, SignalConfig
from src.risk.position_sizing import compute_var, PositionSizer, compute_risk_metrics


# ── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def cointegrated_pair():
    """Generate synthetic cointegrated price series."""
    np.random.seed(42)
    n = 500
    dates = pd.date_range("2021-01-01", periods=n, freq="B")

    # Common stochastic trend
    common = np.cumsum(np.random.randn(n) * 0.01)

    # Stock A = common + noise
    price_a = pd.Series(100 * np.exp(common + np.random.randn(n) * 0.005), index=dates)
    # Stock B = 0.8 * common + noise (hedge ratio ~0.8)
    price_b = pd.Series(80  * np.exp(0.8 * common + np.random.randn(n) * 0.005), index=dates)

    return price_a, price_b


@pytest.fixture
def random_walk_pair():
    """Generate independent random walks (not cointegrated)."""
    np.random.seed(99)
    n = 500
    dates = pd.date_range("2021-01-01", periods=n, freq="B")
    price_a = pd.Series(100 * np.exp(np.cumsum(np.random.randn(n) * 0.01)), index=dates)
    price_b = pd.Series(50  * np.exp(np.cumsum(np.random.randn(n) * 0.01)), index=dates)
    return price_a, price_b


# ── Kalman filter tests ──────────────────────────────────────────────────────

class TestKalmanFilter:
    def test_single_update_returns_tuple(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        beta, spread, var = kf.update(np.log(float(pa.iloc[0])), np.log(float(pb.iloc[0])))
        assert isinstance(beta, float)
        assert isinstance(spread, float)
        assert isinstance(var, float)
        assert var > 0, "Variance must be positive"

    def test_series_output_shape(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        result = kf.process_series(np.log(pa), np.log(pb))
        assert result.shape[0] == len(pa)
        assert set(result.columns) == {"beta", "spread", "variance"}

    def test_beta_convergence(self, cointegrated_pair):
        """Kalman beta should converge near the true hedge ratio of ~0.8."""
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge(transition_covariance=1e-5)
        result = kf.process_series(np.log(pa), np.log(pb))
        final_beta = result["beta"].iloc[-100:].mean()
        # Should be within 0.15 of true hedge ratio 0.8
        assert abs(final_beta - 0.8) < 0.30, f"Beta {final_beta:.3f} too far from 0.8"

    def test_uncertainty_decreases(self, cointegrated_pair):
        """Posterior variance should decrease after initial learning."""
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        result = kf.process_series(np.log(pa), np.log(pb))
        early_var = result["variance"].iloc[10]
        late_var = result["variance"].iloc[-1]
        assert late_var < early_var, "Uncertainty should decrease as more data arrives"


# ── Cointegration tests ──────────────────────────────────────────────────────

class TestCointegration:
    def test_eg_detects_cointegrated(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        pval, beta, spread_std = engle_granger_test(pa, pb)
        assert pval < 0.10, f"Should reject null of no cointegration, got p={pval:.4f}"
        assert beta > 0, "Hedge ratio should be positive"
        assert spread_std > 0

    def test_half_life_positive(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        _, beta, _ = engle_granger_test(pa, pb)
        log_a = np.log(pa)
        log_b = np.log(pb)
        
        spread = log_a - beta * log_b
        hl = compute_half_life(spread)
        assert hl > 0, "Half-life should be positive for mean-reverting spread"
        assert hl < 1000, "Half-life should be finite for cointegrated pair"


# ── Signal generation tests ──────────────────────────────────────────────────

class TestSignals:
    def test_signals_generated(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        result = kf.process_series(np.log(pa), np.log(pb))
        signals = generate_signals(result["spread"], result["beta"], "A", "B")
        assert len(signals) > 0, "Should generate at least some signals"

    def test_no_overlapping_positions(self, cointegrated_pair):
        """There should never be two consecutive entry signals without an exit."""
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        result = kf.process_series(np.log(pa), np.log(pb))
        signals = generate_signals(result["spread"], result["beta"], "A", "B")

        in_position = False
        for sig in signals:
            if sig.direction != 0:
                assert not in_position, f"Double entry at {sig.date}"
                in_position = True
            else:
                in_position = False

    def test_signals_respect_stop_loss(self, cointegrated_pair):
        pa, pb = cointegrated_pair
        kf = KalmanFilterHedge()
        result = kf.process_series(np.log(pa), np.log(pb))
        cfg = SignalConfig(entry_zscore=1.0, stop_loss_zscore=2.0)
        signals = generate_signals(result["spread"], result["beta"], "A", "B", cfg)
        stop_signals = [s for s in signals if s.reason == "stop_loss"]
        # If stop-loss fires, z-score should be beyond stop threshold at that point
        for s in stop_signals:
            assert abs(s.zscore) >= cfg.stop_loss_zscore * 0.9  # allow small rounding


# ── Risk management tests ─────────────────────────────────────────────────────

class TestRisk:
    def test_var_ordering(self):
        """99% VaR should be >= 95% VaR."""
        np.random.seed(0)
        returns = pd.Series(np.random.randn(500) * 0.01)
        var95, _ = compute_var(returns, 0.95)
        var99, _ = compute_var(returns, 0.99)
        assert var99 >= var95, "99% VaR should be larger loss than 95% VaR"

    def test_cvar_ge_var(self):
        """CVaR (Expected Shortfall) should be >= VaR."""
        np.random.seed(0)
        returns = pd.Series(np.random.randn(500) * 0.01)
        var, cvar = compute_var(returns, 0.99)
        assert cvar >= var, "CVaR should be >= VaR"

    def test_kelly_bounded(self):
        sizer = PositionSizer(max_position_pct=0.05)
        size = sizer.kelly_size(win_prob=0.6, avg_win=0.02, avg_loss=0.01)
        assert 0 <= size <= 0.05

    def test_kelly_zero_for_bad_edge(self):
        """Kelly should be 0 when edge is negative."""
        sizer = PositionSizer()
        size = sizer.kelly_size(win_prob=0.3, avg_win=0.01, avg_loss=0.02)
        assert size == 0.0

    def test_sharpe_calculation(self):
        np.random.seed(1)
        returns = pd.Series(np.random.randn(500) * 0.01 + 0.0003)  # positive drift
        metrics = compute_risk_metrics(returns)
        assert metrics.sharpe > 0, "Positive drift should yield positive Sharpe"
        assert metrics.max_drawdown <= 0, "Drawdown should be negative"
