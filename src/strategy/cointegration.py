"""
Cointegration testing module.
Implements Engle-Granger and Johansen tests to identify cointegrated pairs.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from statsmodels.tsa.vector_ar.vecm import coint_johansen
from loguru import logger


@dataclass
class CointResult:
    ticker_a: str
    ticker_b: str
    pvalue_eg: float          # Engle-Granger p-value
    pvalue_johansen: float    # Johansen trace stat p-value
    hedge_ratio: float        # OLS beta (initial estimate)
    half_life: float          # OU half-life in days
    correlation: float        # Return correlation
    spread_mean: float
    spread_std: float
    score: float              # Combined quality score

    @property
    def is_valid(self) -> bool:
        return (
            self.pvalue_eg < 0.05
            and self.pvalue_johansen < 0.05
            and 5 <= self.half_life <= 60
        )


def engle_granger_test(
    price_a: pd.Series, price_b: pd.Series
) -> tuple[float, float, float]:
    """
    Run Engle-Granger cointegration test.

    Returns:
        (p_value, hedge_ratio, spread_std)
    """
    log_a = np.log(price_a)
    log_b = np.log(price_b)

    score, pvalue, _ = coint(log_a, log_b)

    # OLS hedge ratio
    X = np.column_stack([log_b, np.ones(len(log_b))])
    beta, alpha = np.linalg.lstsq(X, log_a, rcond=None)[0]
    spread = log_a - beta * log_b - alpha
    return pvalue, beta, spread.std()


def johansen_test(price_a: pd.Series, price_b: pd.Series) -> float:
    """
    Run Johansen cointegration test.
    Returns approximate p-value based on critical values.
    """
    data = pd.concat([np.log(price_a), np.log(price_b)], axis=1).dropna()
    try:
        result = coint_johansen(data, det_order=0, k_ar_diff=1)
        # Compare trace statistic vs 5% critical value
        trace_stat = result.lr1[0]
        crit_val_5pct = result.cvt[0, 1]  # 5% critical value
        # Convert to pseudo p-value
        if trace_stat > result.cvt[0, 0]:    # > 10% CV
            return 0.01
        elif trace_stat > crit_val_5pct:     # > 5% CV
            return 0.025
        elif trace_stat > result.cvt[0, 2]:  # > 1% CV
            return 0.08
        else:
            return 0.50
    except Exception:
        return 1.0


def compute_half_life(spread: pd.Series) -> float:
    """
    Fit Ornstein-Uhlenbeck process to spread and return half-life.

    The OU process: dS = κ(θ - S)dt + σdW
    Half-life = ln(2) / κ
    """
    spread_lag = spread.shift(1).dropna()
    spread_diff = spread.diff().dropna()

    # Align
    spread_lag = spread_lag.iloc[-len(spread_diff):]

    X = np.column_stack([spread_lag, np.ones(len(spread_lag))])
    beta = np.linalg.lstsq(X, spread_diff, rcond=None)[0]

    kappa = -beta[0]
    if kappa <= 0:
        return np.inf  # Not mean-reverting

    half_life = np.log(2) / kappa
    return float(half_life)


def find_cointegrated_pairs(
    prices: pd.DataFrame,
    max_pairs: int = 20,
    min_correlation: float = 0.70,
    pvalue_threshold: float = 0.05,
) -> list[CointResult]:
    """
    Scan all pairs in the universe for cointegration.

    Args:
        prices: Price dataframe (dates × tickers)
        max_pairs: Maximum number of pairs to return
        min_correlation: Minimum return correlation filter (pre-screen)
        pvalue_threshold: EG p-value threshold

    Returns:
        Sorted list of CointResult objects (best first)
    """
    tickers = prices.columns.tolist()
    returns = np.log(prices / prices.shift(1)).dropna()
    corr_matrix = returns.corr()

    results = []
    n_tested = 0
    n_pairs = len(tickers) * (len(tickers) - 1) // 2
    logger.info(f"Scanning {n_pairs} pairs from {len(tickers)} tickers...")

    for t_a, t_b in combinations(tickers, 2):
        # Pre-screen by correlation (avoids expensive coint tests)
        if abs(corr_matrix.loc[t_a, t_b]) < min_correlation:
            continue

        try:
            pval_eg, hedge_ratio, spread_std = engle_granger_test(
                prices[t_a], prices[t_b]
            )
            n_tested += 1

            if pval_eg > pvalue_threshold * 2:  # Skip expensive Johansen
                continue

            pval_joh = johansen_test(prices[t_a], prices[t_b])

            # Compute spread properties
            log_a = np.log(prices[t_a])
            log_b = np.log(prices[t_b])
            X = np.column_stack([log_b, np.ones(len(log_b))])
            beta, alpha = np.linalg.lstsq(X, log_a, rcond=None)[0]
            spread = log_a - beta * log_b - alpha

            half_life = compute_half_life(spread)
            correlation = float(corr_matrix.loc[t_a, t_b])

            # Composite quality score (lower p-value, better half-life range)
            hl_penalty = abs(np.log(half_life / 15)) if half_life > 0 and half_life != np.inf else 10
            score = -np.log(pval_eg + 1e-8) - np.log(pval_joh + 1e-8) - hl_penalty

            result = CointResult(
                ticker_a=t_a,
                ticker_b=t_b,
                pvalue_eg=pval_eg,
                pvalue_johansen=pval_joh,
                hedge_ratio=hedge_ratio,
                half_life=half_life,
                correlation=correlation,
                spread_mean=float(spread.mean()),
                spread_std=float(spread_std),
                score=score,
            )
            results.append(result)

        except Exception as e:
            logger.debug(f"Pair {t_a}/{t_b} failed: {e}")
            continue

    logger.info(f"Tested {n_tested} pairs, found {len(results)} candidates")

    # Filter and rank
    valid = [r for r in results if r.is_valid]
    valid.sort(key=lambda x: x.score, reverse=True)

    logger.info(f"Valid pairs (both tests pass, 5≤HL≤60): {len(valid)}")
    return valid[:max_pairs]
