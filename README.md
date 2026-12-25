# Event-Driven Backtesting Engine

[![CI](https://github.com/munmo26/Backtest-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/munmo26/Backtest-Engine/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Polars](https://img.shields.io/badge/data-Polars%20%2B%20DuckDB-FFCA28?logo=duckdb&logoColor=black)](https://pola.rs/)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

A strategy-agnostic, event-driven multi-asset financial backtesting engine built in Python with **Polars**, **DuckDB**, and contiguous **NumPy** point-in-time buffers—engineered for mathematical correctness, zero look-ahead bias, accounting integrity, and realistic market friction modeling at S&P 500 scale.

---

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
1. **Pre-Open Corporate Actions:** Apply `SPLIT`, `DIVIDEND` (including dividend-in-lieu for short positions), and `DELIST` settlement to portfolio positions and open `GTC` orders.
2. **Causal Order Execution:** Match open orders strictly satisfying `order.timestamp < t` against raw bar `t` OHLCV, enforcing daily volume participation caps (`Partial Fill`), `LIMIT`/`STOP`/`STOP_LIMIT` trigger rules, spread/slippage, and commission.
3. **End-of-Day Accounting:** Mark positions to market on raw `Close[t]`, accrue daily short borrow cost, and assert both accounting invariants (`AccountingInvariantError` on breach):
   - **Balance Sheet:** `Cash + Long MV + Short MV == NAV`
   - **PnL Reconciliation:** `Initial Capital + Realized PnL + Unrealized PnL + Dividends - Commission - Borrow Cost == NAV`
4. **Strategy Evaluation:** Call `strategy.on_market(event, view, snapshot)` where `view` is an append-only `PointInTimeDataView` physically containing only bars and corporate actions up to `t`.
5. **Batch Risk Sizing & Submission:** Size all daily signals simultaneously (pro-rata scaling under gross leverage and per-name `%NAV` caps to eliminate alphabetical order bias) and enqueue orders for `>= t+1`.

---

## Key Safeguards & Capabilities

| Dimension | Implementation |
|---|---|
| **Anti-Lookahead Bias** | Append-only `PointInTimeDataView` with immutable `window()` arrays; backward price adjustments use only splits/dividends observed on or before `t`. Verified via truncation & future-mutation tests. |
| **Survivorship Bias** | Explicit point-in-time `active_universe` membership blocks opening/increasing non-member tickers; delisted securities settle deterministically at `DELIST` prices. |
| **Execution Realism** | `MARKET`, `LIMIT`, `STOP`, `STOP_LIMIT` orders; `DAY` vs. `GTC` time-in-force; half-spread + bps slippage; bps or per-share commission; daily volume participation caps with partial fills. |
| **Risk & Accounting** | Per-position `%NAV` limit, gross/net leverage caps, pro-rata batch allocation, short borrow cost accrual, double-entry invariant verification every bar. |
| **Performance & Tail Risk** | Net vs. additive Gross return attribution, CAGR, Volatility, Sharpe, Sortino, Max Drawdown & duration, one-sided annualized turnover, Win Rate, Profit Factor, empirical daily VaR (95%) and Expected Shortfall (95%). |

---

## Repository Structure

```text
Backtest-Engine/
├── .github/workflows/ci.yml   # GitHub Actions CI (ruff + pytest + coverage + CLI smoke test)
├── src/backtester/
│   ├── events.py              # Immutable slotted dataclasses (Market/Signal/Order/Fill & snapshots)
│   ├── interfaces.py          # Protocol contracts decoupling all 5 modules (Phase 2 Rust-ready)
│   ├── data.py                # DuckDB/Polars Parquet feed + contiguous NumPy PIT view
│   ├── execution.py           # Causal broker simulator, slippage/commission, volume caps, TIF
│   ├── portfolio.py           # Double-entry ledger, corporate actions, borrow cost, risk sizer
│   ├── metrics.py             # Stateless performance, friction attribution & VaR/ES + Parquet export
│   ├── runner.py              # Deterministic 5-phase event-driven engine loop
│   └── cli.py                 # Click + Rich CLI (generate-sample, run, benchmark)
├── strategies/
│   ├── base.py                # Abstract BaseStrategy interface (decoupled from engine core)
│   └── ma_cross.py            # Reference MA crossover strategy for testing and demos
├── tests/
│   ├── test_accounting.py     # Buy & Hold zero-friction, frictions, shorts, corporate actions, risk
│   ├── test_no_lookahead.py   # Truncation, future mutation, PIT split adjustment, immutability
│   ├── test_execution.py      # Causal guard, Limit/Stop pricing, volume caps, GTC/DAY, halts
│   └── test_metrics_and_cli.py# Exact metric formulas, DuckDB Parquet filters, CLI end-to-end
├── data/sample/               # Small synthetic Parquet fixture for reproducible demos & CI
├── CHANGELOG.md
├── LICENSE
└── pyproject.toml
```

---

## Quickstart

```bash
git clone https://github.com/munmo26/Backtest-Engine.git
cd Backtest-Engine

python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate
pip install -e ".[dev]"

# 1. Generate a synthetic multi-asset dataset (raw bars, PIT universe, splits/dividends/delists)
backtest generate-sample --output-dir data/sample --symbols 20 --days 252

# 2. Run a backtest and export equity_curve.parquet, fills.parquet, closed_trades.parquet & report.json
backtest run \
  --bars data/sample/bars.parquet \
  --universe data/sample/universe.parquet \
  --actions data/sample/corporate_actions.parquet \
  --max-position 0.05 \
  --commission-bps 2 \
  --slippage-bps 5 \
  --output-dir data/sample_out

# 3. Run throughput benchmark
backtest benchmark --symbols 200 --days 1000
```

### Sample CLI Output (`backtest run`)

```text
         Backtest Performance Report
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┓
┃ Metric                         ┃    Value ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━┩
│ Total Return (Net)             │    0.95% │
│ Total Return (Gross)           │    1.61% │
│ CAGR (Net)                     │    0.96% │
│ CAGR (Gross)                   │    1.61% │
│ Annualized Volatility          │    4.35% │
│ Sharpe Ratio                   │    0.241 │
│ Sortino Ratio                  │    0.344 │
│ Max Drawdown                   │   -3.31% │
│ Max DD Duration (Days)         │      113 │
│ Daily VaR (95%)                │   -0.42% │
│ Daily Expected Shortfall (95%) │   -0.57% │
│ Annualized Turnover (1-sided)  │  408.72% │
│ Win Rate                       │   29.63% │
│ Profit Factor                  │    0.880 │
│ Total Commission               │  $163.50 │
│ Total Slippage                 │  $490.50 │
│ Total Borrow Cost              │    $0.00 │
│ Total Dividends (Net)          │  $319.71 │
│ Fills / Closed Trades          │ 166 / 81 │
│ Elapsed Time                   │   0.349s │
└────────────────────────────────┴──────────┘
```

---

## Testing & Code Quality

```bash
ruff check src strategies tests
pytest -v --cov=backtester --cov-report=term-missing
```

- **19 automated tests** across accounting invariants, strict anti-lookahead verification, order execution edge cases, metrics accuracy, DuckDB Parquet filtering, and end-to-end CLI runs.
- **89% overall statement coverage** (`100%` on `runner.py` and `interfaces.py`, `92%` on `data.py`, `91%` on `events.py` and `cli.py`).

---

## Benchmark (Phase 1 Python + NumPy PIT Buffers)

Measured with `MovingAverageCrossStrategy` including per-bar double-entry accounting verification:

| Scale | Total Bars | DataFeed Indexing | Event Loop + Metrics | Throughput |
|---|---:|---:|---:|---:|
| `100 symbols x 500 days` (initial DataFrame path) | 46,792 | 0.283s | 1.885s | 24,820 bars/sec |
| `200 symbols x 1,000 days` (NumPy PIT view) | 186,899 | 0.802s | 1.252s | 149,296 bars/sec |
| `500 symbols x 2,520 days` (10y S&P 500 scale) | 1,181,253 | 5.207s | 8.369s | 141,143 bars/sec |

---

## Assumptions & Limitations

- **Daily Bar Resolution:** `MARKET` orders emitted on `Close[t]` fill on `Open[t+1]`; `LIMIT`/`STOP` fills use deterministic OHLC bounds without intraday tick reconstruction.
- **Dividends:** Credited/debited to cash on `ex_date` (modeling ex-date receivable for continuous NAV).
- **Gross Return Attribution:** First-order additive reconstruction adding cumulative commissions, slippage, and borrow costs back to Net NAV (ignores second-order compounding of saved costs).
- **Phase 2 Roadmap:** For intraday scale or large parameter/walk-forward sweeps, hot loops in `runner`/`execution` can be replaced by an optional **Rust + PyO3** backend behind the existing `Protocol` interfaces without breaking strategy code.

## License

Released under the [MIT License](LICENSE).