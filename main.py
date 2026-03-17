"""
Statistical Arbitrage Engine — Main Entry Point

Usage:
    python main.py --mode backtest --start 2020-01-01 --end 2024-01-01
    python main.py --mode paper
    python main.py --mode scan   # Just find pairs, print results
"""
from __future__ import annotations

import argparse
import yaml
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from src.data.fetcher import fetch_prices, fetch_sp500_tickers, compute_returns
from src.strategy.cointegration import find_cointegrated_pairs
from src.strategy.kalman_filter import kalman_batch
from src.strategy.signals import generate_signals, SignalConfig
from src.risk.position_sizing import RiskMonitor, compute_risk_metrics
from src.execution.backtester import BacktestEngine, BacktestConfig


def load_config(path: str = "config/settings.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_backtest(cfg: dict, start: str, end: str):
    logger.info("=" * 60)
    logger.info("STATISTICAL ARBITRAGE ENGINE — BACKTEST MODE")
    logger.info(f"Period: {start} → {end}")
    logger.info("=" * 60)

    # ── 1. Data ───────────────────────────────────────────────────
    logger.info("Step 1/5: Fetching price data...")
    tickers = fetch_sp500_tickers()[:cfg["universe"]["n_stocks"]]
    prices = fetch_prices(tickers, start=start, end=end, use_cache=True)

    # ── 2. Pair Selection ─────────────────────────────────────────
    logger.info("Step 2/5: Running cointegration tests...")
    pairs = find_cointegrated_pairs(
        prices,
        max_pairs=cfg["pair_selection"]["max_pairs"],
        min_correlation=cfg["pair_selection"]["correlation_threshold"],
        pvalue_threshold=cfg["pair_selection"]["min_coint_pvalue"],
    )

    if not pairs:
        logger.error("No cointegrated pairs found. Try relaxing thresholds.")
        return

    logger.info(f"\nTop 5 pairs by quality score:")
    for p in pairs[:5]:
        logger.info(
            f"  {p.ticker_a}/{p.ticker_b} | "
            f"EG p={p.pvalue_eg:.4f} | "
            f"JH p={p.pvalue_johansen:.4f} | "
            f"HL={p.half_life:.1f}d | "
            f"ρ={p.correlation:.3f}"
        )

    # ── 3. Kalman Filter + Signal Generation ─────────────────────
    logger.info("\nStep 3/5: Running Kalman filters and generating signals...")
    signal_config = SignalConfig(
        entry_zscore=cfg["signals"]["entry_zscore"],
        exit_zscore=cfg["signals"]["exit_zscore"],
        stop_loss_zscore=cfg["signals"]["stop_loss_zscore"],
        max_holding_days=cfg["signals"]["max_holding_days"],
    )

    all_signals = {}
    for pair in pairs:
        if pair.ticker_a not in prices.columns or pair.ticker_b not in prices.columns:
            continue
        kf_result = kalman_batch(prices, pair.ticker_a, pair.ticker_b)
        signals = generate_signals(
            spread=kf_result["spread"],
            beta=kf_result["beta"],
            ticker_a=pair.ticker_a,
            ticker_b=pair.ticker_b,
            config=signal_config,
        )
        if signals:
            all_signals[(pair.ticker_a, pair.ticker_b)] = signals

    total_signals = sum(len(s) for s in all_signals.values())
    logger.info(f"Generated {total_signals} signals across {len(all_signals)} pairs")

    # ── 4. Backtest ───────────────────────────────────────────────
    logger.info("\nStep 4/5: Running vectorized backtest...")
    bt_config = BacktestConfig(
        commission_bps=cfg["execution"]["commission_bps"],
        slippage_bps=cfg["execution"]["slippage_bps"],
        initial_capital=cfg["execution"]["initial_capital"],
        dollar_per_leg=cfg["execution"]["initial_capital"]
        * cfg["risk"]["max_position_pct"],
    )
    engine = BacktestEngine(config=bt_config)
    equity_curve = engine.run(prices, all_signals)

    # ── 5. Results ────────────────────────────────────────────────
    logger.info("\nStep 5/5: Computing performance metrics...")
    stats = engine.performance_stats(equity_curve)
    trade_df = engine.trade_summary()

    logger.info("\n" + "=" * 60)
    logger.info("BACKTEST RESULTS")
    logger.info("=" * 60)
    logger.info(f"  Total trades:        {stats.get('total_trades', 0)}")
    logger.info(f"  Win rate:            {stats.get('win_rate', 0):.1%}")
    logger.info(f"  Annual return:       {stats.get('annual_return', 0):.1%}")
    logger.info(f"  Annual volatility:   {stats.get('annual_vol', 0):.1%}")
    logger.info(f"  Sharpe ratio:        {stats.get('sharpe_ratio', 0):.2f}")
    logger.info(f"  Max drawdown:        {stats.get('max_drawdown', 0):.1%}")
    logger.info(f"  Calmar ratio:        {stats.get('calmar_ratio', 0):.2f}")
    logger.info(f"  Avg holding days:    {stats.get('avg_holding_days', 0):.1f}")
    logger.info("=" * 60)

    # Save outputs
    equity_curve.to_csv("logs/equity_curve.csv")
    trade_df.to_csv("logs/trades.csv", index=False)
    logger.info("Results saved to logs/equity_curve.csv and logs/trades.csv")

    return equity_curve, stats, trade_df


def run_paper(cfg: dict):
    """Paper trading mode: runs signals on live data, no real execution."""
    logger.info("PAPER TRADING MODE — No real orders placed")
    # Production implementation would connect to a broker API (e.g. Alpaca)
    # and stream live prices via WebSocket
    logger.info("Fetching latest 252 days for pair recalibration...")
    tickers = fetch_sp500_tickers()[:cfg["universe"]["n_stocks"]]
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    start = (pd.Timestamp.today() - pd.Timedelta(days=365)).strftime("%Y-%m-%d")
    prices = fetch_prices(tickers, start=start, end=end)
    pairs = find_cointegrated_pairs(prices, max_pairs=5)
    logger.info(f"Active pairs: {[(p.ticker_a, p.ticker_b) for p in pairs]}")
    logger.info("In live mode, signals would be checked every minute during market hours.")


def main():
    parser = argparse.ArgumentParser(description="Statistical Arbitrage Engine")
    parser.add_argument("--mode", choices=["backtest", "paper", "scan"], default="backtest")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2024-01-01")
    parser.add_argument("--config", default="config/settings.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)

    if args.mode == "backtest":
        run_backtest(cfg, args.start, args.end)
    elif args.mode == "paper":
        run_paper(cfg)
    elif args.mode == "scan":
        tickers = fetch_sp500_tickers()[:cfg["universe"]["n_stocks"]]
        prices = fetch_prices(tickers, start=args.start, end=args.end)
        pairs = find_cointegrated_pairs(prices)
        for p in pairs:
            print(f"{p.ticker_a}/{p.ticker_b}: EG={p.pvalue_eg:.4f}, HL={p.half_life:.1f}d")


if __name__ == "__main__":
    main()
