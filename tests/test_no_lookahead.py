from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from backtester.data import ParquetDataFeed
from backtester.events import RiskLimits
from backtester.execution import (
    BpsCommission,
    FixedBpsSlippage,
    SimulatedExecutionEngine,
)
from backtester.portfolio import StandardPortfolio
from backtester.runner import BacktestEngine
from strategies.ma_cross import MovingAverageCrossStrategy


def _build_synthetic_dataset(n_days: int = 40) -> tuple[pl.DataFrame, pl.DataFrame]:
    base = datetime(2024, 1, 2, tzinfo=UTC)
    rows: list[dict[str, object]] = []
    for i in range(n_days):
        dt = base + timedelta(days=i)
        # Oscillating multi-asset paths that trigger multiple MA crossovers.
        p_a = 100.0 + 12.0 * math.sin(i / 3.0) + 0.2 * i
        p_b = 50.0 + 8.0 * math.cos(i / 2.5) + 0.1 * i
        for sym, price in (("SYM_A", p_a), ("SYM_B", p_b)):
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": dt,
                    "open": price,
                    "high": price * 1.01,
                    "low": price * 0.99,
                    "close": price * 1.002,
                    "volume": 500_000.0,
                }
            )
    bars_df = pl.DataFrame(rows)
    actions_df = pl.DataFrame(
        {
            "symbol": ["SYM_A"],
            "ex_date": [base + timedelta(days=10)],
            "action_type": ["DIVIDEND"],
            "value": [0.5],
        }
    )
    return bars_df, actions_df


def _run_ma_backtest(bars_df: pl.DataFrame, actions_df: pl.DataFrame):
    feed = ParquetDataFeed(bars_df=bars_df, corporate_actions_df=actions_df)
    strategy = MovingAverageCrossStrategy(
        fast_window=3,
        slow_window=7,
        target_weight=0.40,
        allow_short=True,
    )
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(
            max_position_pct_nav=0.40,
            max_gross_leverage=1.5,
            allow_short=True,
        ),
        integer_shares=True,
    )
    execution = SimulatedExecutionEngine(
        slippage_model=FixedBpsSlippage(spread_bps=2.0, slippage_bps=5.0),
        commission_model=BpsCommission(commission_bps=5.0),
    )
    return BacktestEngine(feed, strategy, portfolio, execution).run()


def test_strict_no_lookahead_under_truncation_and_future_mutation() -> None:
    bars_full, actions_full = _build_synthetic_dataset(n_days=40)
    cutoff_ts = datetime(2024, 1, 2, tzinfo=UTC) + timedelta(days=20)

    # 1. Full run
    res_full = _run_ma_backtest(bars_full, actions_full)

    # 2. Truncated run: delete everything after cutoff_ts
    bars_trunc = bars_full.filter(pl.col("timestamp") <= cutoff_ts)
    actions_trunc = actions_full.filter(pl.col("ex_date") <= cutoff_ts)
    res_trunc = _run_ma_backtest(bars_trunc, actions_trunc)

    # 3. Mutated future run: radically distort prices and inject a split/delist after cutoff_ts
    bars_mutated = bars_full.with_columns(
        pl.when(pl.col("timestamp") > cutoff_ts)
        .then(pl.col("open") * 10.0)
        .otherwise(pl.col("open"))
        .alias("open"),
        pl.when(pl.col("timestamp") > cutoff_ts)
        .then(pl.col("high") * 10.0)
        .otherwise(pl.col("high"))
        .alias("high"),
        pl.when(pl.col("timestamp") > cutoff_ts)
        .then(pl.col("low") * 10.0)
        .otherwise(pl.col("low"))
        .alias("low"),
        pl.when(pl.col("timestamp") > cutoff_ts)
        .then(pl.col("close") * 10.0)
        .otherwise(pl.col("close"))
        .alias("close"),
    )
    future_actions = pl.DataFrame(
        {
            "symbol": ["SYM_A", "SYM_B"],
            "ex_date": [cutoff_ts + timedelta(days=2), cutoff_ts + timedelta(days=5)],
            "action_type": ["SPLIT", "DELIST"],
            "value": [4.0, 1.0],
        }
    )
    actions_mutated = pl.concat([actions_full, future_actions])
    res_mutated = _run_ma_backtest(bars_mutated, actions_mutated)

    snaps_full_cut = [s for s in res_full.snapshots if s.timestamp <= cutoff_ts]
    snaps_mut_cut = [s for s in res_mutated.snapshots if s.timestamp <= cutoff_ts]
    fills_full_cut = [f for f in res_full.fills if f.timestamp <= cutoff_ts]
    fills_mut_cut = [f for f in res_mutated.fills if f.timestamp <= cutoff_ts]

    assert len(fills_full_cut) > 0, "Strategy must actually trade before cutoff to validate."
    assert snaps_full_cut == list(res_trunc.snapshots)
    assert snaps_full_cut == snaps_mut_cut
    assert fills_full_cut == list(res_trunc.fills)
    assert fills_full_cut == fills_mut_cut


def test_point_in_time_adjustment_has_no_future_split_leak() -> None:
    base = datetime(2024, 1, 2, tzinfo=UTC)
    dates = [base + timedelta(days=i) for i in range(6)]
    # 4-for-1 split occurs on Day 4: raw close drops from 400 to 100.
    closes = [400.0, 404.0, 408.0, 412.0, 103.0, 105.0]
    bars_df = pl.DataFrame(
        {
            "symbol": ["NVDA"] * 6,
            "timestamp": dates,
            "open": closes,
            "high": closes,
            "low": closes,
            "close": closes,
            "volume": [1000.0, 1000.0, 1000.0, 1000.0, 4000.0, 4000.0],
        }
    )
    actions_df = pl.DataFrame(
        {
            "symbol": ["NVDA"],
            "ex_date": [dates[4]],
            "action_type": ["SPLIT"],
            "value": [4.0],
        }
    )

    feed = ParquetDataFeed(bars_df=bars_df, corporate_actions_df=actions_df)
    observed_day0_close_by_day: list[float] = []

    for _event in feed:
        hist = feed.view.history(symbols=["NVDA"], lookback=10, adjusted=True)
        # First bar's close as observed at current_timestamp:
        observed_day0_close_by_day.append(float(hist["close"][0]))

    # Before Day 4 (Days 0..3), Day 0's adjusted close MUST remain 400.0 (no future split leak!).
    for day_idx in range(4):
        assert observed_day0_close_by_day[day_idx] == pytest.approx(400.0)

    # On Day 4 and Day 5 (once split occurred), Day 0's adjusted close becomes 400 / 4 = 100.0.
    assert observed_day0_close_by_day[4] == pytest.approx(100.0)
    assert observed_day0_close_by_day[5] == pytest.approx(100.0)


def test_orders_strictly_fill_after_signal_timestamp() -> None:
    bars_df, actions_df = _build_synthetic_dataset(n_days=25)
    res = _run_ma_backtest(bars_df, actions_df)

    # Verify every fill happened on a bar open strictly after signal/order generation.
    assert len(res.fills) > 0
    ts_to_bars = {
        row["timestamp"]: row
        for row in bars_df.filter(pl.col("symbol") == "SYM_A").iter_rows(named=True)
    }
    for fill in res.fills:
        if fill.symbol == "SYM_A":
            assert fill.reference_price == pytest.approx(ts_to_bars[fill.timestamp]["open"])

def test_window_is_immutable_and_matches_history() -> None:
    bars_df, actions_df = _build_synthetic_dataset(n_days=15)
    feed = ParquetDataFeed(bars_df=bars_df, corporate_actions_df=actions_df)

    for _ev in feed:
        win = feed.view.window("SYM_A", "close", lookback=10, adjusted=True)
        hist = feed.view.history(["SYM_A"], lookback=10, adjusted=True)
        assert win.tolist() == pytest.approx(hist["close"].to_list())
        with pytest.raises(ValueError, match="read-only"):
            win[0] = -999.0