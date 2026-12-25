# Changelog

All notable changes to this project will be documented in this file.

## [0.1.0] - 2026-12-25

### Added
- **Event-Driven Core (`runner.py`, `events.py`, `interfaces.py`):** Deterministic 5-phase per-bar simulation loop (`MarketEvent` -> `FillEvent` -> `Portfolio` -> `SignalEvent` -> `OrderEvent`) with immutable, slotted dataclasses and `Protocol` contracts.
- **Point-in-Time Data Layer (`data.py`):** DuckDB/Polars Parquet ingestion with append-only `PointInTimeDataView`, contiguous NumPy buffers (`window()`), incremental point-in-time backward adjustments for splits/dividends, and survivorship-bias-free `active_universe` membership.
- **Realistic Execution Engine (`execution.py`):** Strict causal fill guard (`order.timestamp < event.timestamp`), `MARKET`/`LIMIT`/`STOP`/`STOP_LIMIT` orders, half-spread + bps slippage, bps/per-share commission, daily volume participation caps with `DAY`/`GTC` partial fills, and pre-open `SPLIT`/`DELIST` order adjustments.
- **Double-Entry Portfolio & Risk (`portfolio.py`):** Per-bar balance-sheet and PnL reconciliation invariants (`AccountingInvariantError`), pro-rata batch risk sizing under `%NAV` and gross leverage caps, short borrow cost accrual, and dividend-in-lieu handling.
- **Performance & Tail-Risk Analytics (`metrics.py`):** Net vs. additive Gross return attribution, CAGR, Sharpe, Sortino, Max Drawdown & duration, one-sided annualized turnover, Win Rate, Profit Factor, empirical daily VaR (95%), Expected Shortfall (95%), and Polars Parquet exporters.
- **CLI & Benchmarking (`cli.py`):** `backtest generate-sample`, `backtest run`, and `backtest benchmark` commands with Rich terminal tables.
- **Verification & CI (`tests/`, `.github/workflows/ci.yml`):** 19 automated `pytest` tests (~89% coverage) including anti-lookahead truncation/mutation checks, accounting invariants, execution edge cases, and GitHub Actions CI.