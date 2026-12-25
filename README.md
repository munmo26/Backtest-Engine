# Event-Driven Backtesting Engine

A strategy-agnostic, event-driven multi-asset financial backtesting engine built in Python with **Polars** and **DuckDB**, focused on mathematical correctness, point-in-time data integrity, accounting invariants, and realistic execution modeling.

## Architecture

```text
Parquet / DuckDB
      |
      v
+-------------+  MarketEvent(t)   +--------------+  SignalEvent(t)   +----------------+
|  DataFeed   | ----------------> |   Strategy   | ----------------> |   Portfolio    |
| (PIT View)  |                   |  (Decoupled) |                   | (Risk/Ledger)  |
+-------------+                   +--------------+                   +-------+--------+
                                                                             | OrderEvent(t)
                                                                             v
+-------------+  BacktestResult   +--------------+   FillEvent(t+1)  +----------------+
|   Metrics   | <---------------- |  Runner Loop | <---------------- |   Execution    |
| (VaR/ES/..) |                   |  (5-Phase)   |                   | (Broker Sim)   |
+-------------+                   +--------------+                   +----------------+
```

### Deterministic 5-Phase Per-Bar Cycle (`runner.py`)
For each cross-sectional `MarketEvent(t)`:
1. **Pre-Open Corporate Actions:** Apply `SPLIT`, `DIVIDEND` (including dividend-in-lieu for shorts), and `DELIST` settlement to portfolio positions and open `GTC` orders.
2. **Causal Order Execution:** Match open orders strictly satisfying `order.timestamp < t` against raw bar `t` OHLCV, applying volume participation caps (`Partial Fill`), `LIMIT`/`STOP`/`STOP_LIMIT` triggers, slippage/spread, and commission.
3. **End-of-Day Accounting:** Mark positions to market on raw `Close[t]`, accrue daily short borrow cost, and assert both accounting invariants:
   - Balance sheet: `Cash + Long MV + Short MV == NAV`
   - PnL reconciliation: `Initial Capital + Realized PnL + Unrealized PnL + Dividends - Commission - Borrow Cost == NAV`
4. **Strategy Evaluation:** Call `strategy.on_market(event, view, snapshot)` where `view` is an append-only `PointInTimeDataView` physically containing only bars and corporate actions up to `t`.
5. **Batch Risk Sizing & Submission:** Size all daily signals together (pro-rata scaling under gross leverage and per-name `%NAV` caps to eliminate alphabetical order bias) and enqueue orders for `>= t+1`.

## Key Safeguards
- **Structural Anti-Lookahead:** Strategies never receive a full DataFrame; backward price adjustments (`adjusted=True`) use only corporate actions observed on or before `t`. Verified via truncation and future-mutation tests (`tests/test_no_lookahead.py`).
- **Survivorship Bias Protection:** Point-in-time universe membership (`active_universe`) blocks opening/increasing positions in non-member tickers and settles delisted positions at explicit `DELIST` prices.
- **Realistic Market Frictions:** Half-spread + bps slippage, bps/per-share commission, daily volume participation limits with `DAY`/`GTC` handling, short borrow cost, and additive Gross vs. Net return attribution.

## Quickstart

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 1. Generate a synthetic multi-asset sample dataset (bars, universe, corporate actions)
backtest generate-sample --output-dir data/sample --symbols 30 --days 500

# 2. Run a backtest and export Parquet/JSON artifacts
backtest run \
  --bars data/sample/bars.parquet \
  --universe data/sample/universe.parquet \
  --actions data/sample/corporate_actions.parquet \
  --max-position 0.05 \
  --commission-bps 2 \
  --slippage-bps 5 \
  --output-dir data/sample_out

# 3. Run throughput benchmark
backtest benchmark --symbols 100 --days 500
```

## Testing & Linting

```bash
ruff check src strategies tests
pytest -v --cov=backtester --cov-report=term-missing
```

## Benchmark (Phase 1 Python + NumPy PIT Buffers)
Measured with `MovingAverageCrossStrategy` (including daily double-entry accounting invariant checks):

| Scale | Total Bars | DataFeed Indexing | Event Loop + Metrics | Throughput |
|---|---:|---:|---:|---:|
| `100 symbols x 500 days` (initial DataFrame path) | 46,792 | 0.283s | 1.885s | 24,820 bars/sec |
| `200 symbols x 1,000 days` (NumPy PIT view) | 186,899 | 0.802s | 1.252s | 149,296 bars/sec |
| `500 symbols x 2,520 days` (10y S&P 500 scale) | 1,181,253 | 5.207s | 8.369s | 141,143 bars/sec |

## Assumptions & Current Limitations
- **Daily Bar Execution:** `MARKET` orders emitted on `Close[t]` fill on `Open[t+1]`; `LIMIT`/`STOP` fills use deterministic OHLC bounds without intraday tick reconstruction.
- **Dividends:** Credited/debited to cash on `ex_date` (modeling ex-date dividend receivable for continuous NAV).
- **Gross Return Attribution:** Reconstructed additively by adding cumulative commissions, slippage, and borrow costs back to Net NAV (does not model second-order compounding of saved friction).
- **Phase 2 Roadmap:** Profile large-scale universes (`500 symbols x 10-15 years`) first; optimize `PointInTimeDataView.history()` and, if warranted by profiling, replace hot loops in `runner`/`execution` with an optional **Rust + PyO3** backend behind the same `Protocol` interfaces.