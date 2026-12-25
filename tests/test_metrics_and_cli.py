from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pytest
from click.testing import CliRunner

from backtester.cli import generate_synthetic_dataset, main
from backtester.data import ParquetDataFeed
from backtester.events import (
    BacktestResult,
    ClosedTrade,
    PortfolioSnapshot,
    SignalDirection,
)
from backtester.metrics import (
    StandardMetricsEngine,
    closed_trades_frame,
    equity_curve_frame,
    fills_frame,
)


def _snap(
    ts: datetime,
    nav: float,
    comm: float = 0.0,
    slip: float = 0.0,
    borrow: float = 0.0,
    turnover: float = 0.0,
) -> PortfolioSnapshot:
    return PortfolioSnapshot(
        timestamp=ts,
        cash=nav,
        long_market_value=0.0,
        short_market_value=0.0,
        nav=nav,
        gross_exposure=0.0,
        net_exposure=0.0,
        leverage=0.0,
        daily_turnover=turnover,
        cum_commission=comm,
        cum_slippage=slip,
        cum_borrow_cost=borrow,
        cum_dividends=0.0,
        positions=MappingProxyType({}),
    )


def test_metrics_exact_cagr_drawdown_tail_risk_and_gross_attribution() -> None:
    base = datetime(2024, 1, 1, tzinfo=UTC)
    navs = [100.0, 110.0, 88.0, 99.0, 105.0, 121.0]
    snaps = tuple(
        _snap(
            ts=base + timedelta(days=i),
            nav=nav,
            comm=float(i) * 0.5,
            slip=float(i) * 0.3,
            borrow=float(i) * 0.2,
            turnover=0.20,
        )
        for i, nav in enumerate(navs)
    )
    trades = (
        ClosedTrade(
            "A", SignalDirection.LONG, base, base + timedelta(days=1), 10, 10, 12, 20, 1, 0, 19
        ),
        ClosedTrade(
            "B", SignalDirection.LONG, base, base + timedelta(days=2), 10, 10, 9, -10, 1, 0, -11
        ),
        ClosedTrade(
            "C", SignalDirection.SHORT, base, base + timedelta(days=3), 10, 10, 9, 10, 0.5, 0, 9.5
        ),
    )

    result = BacktestResult(
        snapshots=snaps,
        fills=(),
        closed_trades=trades,
        initial_capital=100.0,
    )
    report = StandardMetricsEngine().compute(result, risk_free_rate=0.0, trading_days_per_year=252)

    # Net return = 21%, total friction = 5.0 -> Gross NAV = 126 -> Gross return = 26%.
    assert report.total_return_net == pytest.approx(0.21, rel=1e-12)
    assert report.total_return_gross == pytest.approx(0.26, rel=1e-12)
    assert report.cagr_net == pytest.approx((1.21) ** (252.0 / 5.0) - 1.0, rel=1e-12)
    assert report.cagr_gross == pytest.approx((1.26) ** (252.0 / 5.0) - 1.0, rel=1e-12)

    # Peak day 1 (110), trough day 2 (88 -> -20%), below peak through day 4 (3 days).
    assert report.max_drawdown == pytest.approx(-0.20, rel=1e-12)
    assert report.max_drawdown_duration_days == 3

    rets = np.array([110 / 100 - 1, 88 / 110 - 1, 99 / 88 - 1, 105 / 99 - 1, 121 / 105 - 1])
    expected_var = float(np.quantile(rets, 0.05))
    expected_es = float(np.mean(rets[rets <= expected_var]))
    assert report.var_95 == pytest.approx(expected_var, rel=1e-12)
    assert report.expected_shortfall_95 == pytest.approx(expected_es, rel=1e-12)
    assert report.expected_shortfall_95 <= report.var_95 + 1e-12

    assert report.win_rate == pytest.approx(2.0 / 3.0, rel=1e-12)
    assert report.profit_factor == pytest.approx(28.5 / 11.0, rel=1e-12)
    assert report.annualized_turnover == pytest.approx(0.5 * 0.20 * 252.0, rel=1e-12)

    assert equity_curve_frame(result).height == 6
    assert fills_frame(result).height == 0
    assert closed_trades_frame(result).height == 3


def test_metrics_handles_empty_and_all_winning_trades() -> None:
    empty_res = BacktestResult(snapshots=(), fills=(), closed_trades=(), initial_capital=100_000.0)
    rep_empty = StandardMetricsEngine().compute(empty_res)
    assert rep_empty.total_return_net == 0.0
    assert rep_empty.profit_factor == 0.0

    base = datetime(2024, 1, 1, tzinfo=UTC)
    snaps = (
        _snap(base, 100.0),
        _snap(base + timedelta(days=1), 105.0),
        _snap(base + timedelta(days=2), 110.0),
    )
    win_trade = (
        ClosedTrade(
            "W", SignalDirection.LONG, base, base + timedelta(days=2), 1, 100, 110, 10, 0, 0, 10
        ),
    )
    rep_win = StandardMetricsEngine().compute(
        BacktestResult(snapshots=snaps, fills=(), closed_trades=win_trade, initial_capital=100.0)
    )
    assert rep_win.win_rate == pytest.approx(1.0)
    assert math.isinf(rep_win.profit_factor)
    assert math.isinf(rep_win.sortino_ratio)


def test_parquet_from_parquet_duckdb_filters_roundtrip(tmp_path: Path) -> None:
    bars_df, universe_df, actions_df = generate_synthetic_dataset(n_symbols=6, n_days=40, seed=11)
    bars_p = tmp_path / "bars.parquet"
    uni_p = tmp_path / "universe.parquet"
    ca_p = tmp_path / "actions.parquet"
    bars_df.write_parquet(bars_p)
    universe_df.write_parquet(uni_p)
    actions_df.write_parquet(ca_p)

    all_dates = sorted(bars_df["timestamp"].unique().to_list())
    feed = ParquetDataFeed.from_parquet(
        bars_path=bars_p,
        universe_path=uni_p,
        corporate_actions_path=ca_p,
        start_date=all_dates[5],
        end_date=all_dates[20],
        symbols=["SYM000", "SYM001"],
    )

    events = list(feed)
    assert len(events) > 0
    for ev in events:
        assert all_dates[5] <= ev.timestamp <= all_dates[20]
        assert set(ev.bars.keys()).issubset({"SYM000", "SYM001"})


def test_cli_end_to_end_generate_run_and_benchmark(tmp_path: Path) -> None:
    runner = CliRunner()
    sample_dir = tmp_path / "sample"
    out_dir = tmp_path / "out"

    res_gen = runner.invoke(
        main,
        ["generate-sample", "--output-dir", str(sample_dir), "--symbols", "10", "--days", "90"],
    )
    assert res_gen.exit_code == 0, res_gen.output
    assert (sample_dir / "bars.parquet").exists()
    assert (sample_dir / "universe.parquet").exists()
    assert (sample_dir / "corporate_actions.parquet").exists()

    res_run = runner.invoke(
        main,
        [
            "run",
            "--bars",
            str(sample_dir / "bars.parquet"),
            "--universe",
            str(sample_dir / "universe.parquet"),
            "--actions",
            str(sample_dir / "corporate_actions.parquet"),
            "--fast-window",
            "5",
            "--slow-window",
            "15",
            "--max-position",
            "0.10",
            "--output-dir",
            str(out_dir),
        ],
    )
    assert res_run.exit_code == 0, res_run.output
    assert (out_dir / "equity_curve.parquet").exists()
    assert (out_dir / "fills.parquet").exists()
    assert (out_dir / "closed_trades.parquet").exists()
    report_json = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "cagr_net" in report_json
    assert "expected_shortfall_95" in report_json

    res_bench = runner.invoke(main, ["benchmark", "--symbols", "10", "--days", "60"])
    assert res_bench.exit_code == 0, res_bench.output
    assert "Throughput" in res_bench.output