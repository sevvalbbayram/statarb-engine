"""
Signal generation from spread z-scores.

Entry/exit logic with state machine to prevent overlapping trades.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
import pandas as pd


class PositionState(Enum):
    FLAT = "flat"
    LONG_SPREAD = "long_spread"    # Long A, Short B
    SHORT_SPREAD = "short_spread"  # Short A, Long B


@dataclass
class Signal:
    date: pd.Timestamp
    ticker_a: str
    ticker_b: str
    direction: int          # +1 = long spread, -1 = short spread, 0 = close
    zscore: float
    beta: float             # Kalman hedge ratio at signal time
    spread: float
    reason: str             # "entry_long", "entry_short", "exit", "stop_loss"


@dataclass
class SignalConfig:
    entry_zscore: float = 2.0
    exit_zscore: float = 0.5
    stop_loss_zscore: float = 3.5
    max_holding_days: int = 30
    zscore_window: int = 30


def generate_signals(
    spread: pd.Series,
    beta: pd.Series,
    ticker_a: str,
    ticker_b: str,
    config: Optional[SignalConfig] = None,
) -> list[Signal]:
    """
    Generate entry/exit signals from spread z-score.

    State machine logic:
    - FLAT → LONG if zscore < -entry_z
    - FLAT → SHORT if zscore > +entry_z
    - LONG → FLAT if zscore > -exit_z OR zscore < -stop_z OR holding > max_days
    - SHORT → FLAT if zscore < +exit_z OR zscore > +stop_z OR holding > max_days
    """
    if config is None:
        config = SignalConfig()

    # Compute rolling z-score
    rolling_mean = spread.rolling(config.zscore_window).mean()
    rolling_std = spread.rolling(config.zscore_window).std()
    zscore = (spread - rolling_mean) / rolling_std.replace(0, np.nan)
    zscore = zscore.dropna()

    signals: list[Signal] = []
    state = PositionState.FLAT
    entry_date: Optional[pd.Timestamp] = None

    for date, z in zscore.items():
        if pd.isna(z):
            continue

        b = float(beta.loc[date]) if date in beta.index else 1.0
        s = float(spread.loc[date]) if date in spread.index else 0.0
        holding_days = (date - entry_date).days if entry_date else 0

        if state == PositionState.FLAT:
            if z < -config.entry_zscore:
                # Spread is too low → expect it to rise → long A, short B
                signals.append(Signal(date, ticker_a, ticker_b, +1, z, b, s, "entry_long"))
                state = PositionState.LONG_SPREAD
                entry_date = date

            elif z > config.entry_zscore:
                # Spread is too high → expect it to fall → short A, long B
                signals.append(Signal(date, ticker_a, ticker_b, -1, z, b, s, "entry_short"))
                state = PositionState.SHORT_SPREAD
                entry_date = date

        elif state == PositionState.LONG_SPREAD:
            if z > -config.exit_zscore:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "exit"))
                state = PositionState.FLAT
                entry_date = None
            elif z < -config.stop_loss_zscore:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "stop_loss"))
                state = PositionState.FLAT
                entry_date = None
            elif holding_days > config.max_holding_days:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "timeout"))
                state = PositionState.FLAT
                entry_date = None

        elif state == PositionState.SHORT_SPREAD:
            if z < config.exit_zscore:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "exit"))
                state = PositionState.FLAT
                entry_date = None
            elif z > config.stop_loss_zscore:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "stop_loss"))
                state = PositionState.FLAT
                entry_date = None
            elif holding_days > config.max_holding_days:
                signals.append(Signal(date, ticker_a, ticker_b, 0, z, b, s, "timeout"))
                state = PositionState.FLAT
                entry_date = None

    # Force close any open position at end
    if state != PositionState.FLAT and len(zscore) > 0:
        last_date = zscore.index[-1]
        last_z = float(zscore.iloc[-1])
        last_b = float(beta.iloc[-1]) if len(beta) > 0 else 1.0
        last_s = float(spread.iloc[-1]) if len(spread) > 0 else 0.0
        signals.append(Signal(last_date, ticker_a, ticker_b, 0, last_z, last_b, last_s, "end_of_data"))

    return signals
