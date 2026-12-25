from __future__ import annotations

import importlib
import json
import math
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import click
import numpy as np
import polars as pl
from rich.console import Console
from rich.table import Table

from backtester.data import ParquetDataFeed
from backtester.events import PerformanceReport, RiskLimits
from backtester.execution import (
    BpsCommission,
    FixedBpsSlippage,
    SimulatedExecutionEngine,
)
from backtester.interfaces import Strategy
from backtester.metrics import (
    StandardMetricsEngine,
    closed_trades_frame,
    equity_curve_frame,
    fills_frame,
    report_to_dict,
)
from backtester.portfolio import StandardPortfolio
from backtester.runner import BacktestEngine

console = Console()


def _parse_iso_utc(date_str: str | None) -> datetime | None:
    if not date_str:
        return None
    dt = datetime.fromisoformat(date_str)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _load_strategy(
    spec: str,
    fast_window: int,
    slow_window: int,
    target_weight: float,
    allow_short: bool,
) -> Strategy:
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)

    if spec == "ma_cross":
        mod = importlib.import_module("strategies.ma_cross")
        return mod.MovingAverageCrossStrategy(
            fast_window=fast_window,
            slow_window=slow_window,
            target_weight=target_weight,
            allow_short=allow_short,
        )

    if ":" not in spec:
        raise click.BadParameter("Strategy must be 'ma_cross' or 'module.path:ClassName'.")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls()


def generate_synthetic_dataset(
    n_symbols: int = 20,
    n_days: int = 252,
    seed: int = 42,
    start_date: datetime | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Generate a deterministic synthetic multi-asset dataset with raw OHLCV bars,
    point-in-time universe membership, splits, dividends, and delistings.
    """
    rng = np.random.default_rng(seed)
    start = start_date or datetime(2020, 1, 2, tzinfo=UTC)

    dates: list[datetime] = []
    cur = start
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur)
        cur += timedelta(days=1)

    bar_rows: list[dict[str, object]] = []
    uni_rows: list[dict[str, object]] = []
    action_rows: list[dict[str, object]] = []

    for idx in range(n_symbols):
        sym = f"SYM{idx:03d}"
        s0 = float(rng.uniform(25.0, 250.0))
        mu = float(rng.uniform(-0.02, 0.14)) / 252.0
        sigma = float(rng.uniform(0.15, 0.38)) / math.sqrt(252.0)

        if idx < max(1, int(n_symbols * 0.8)):
            entry_day = 0
        else:
            entry_day = int(rng.integers(10, max(11, n_days // 3)))

        delist_day: int | None = None
        low_delist = max(entry_day + 20, n_days // 2)
        high_delist = n_days - 5
        if n_symbols >= 5 and idx % 10 == 9 and low_delist < high_delist:
            delist_day = int(rng.integers(low_delist, high_delist))

        split_day: int | None = None
        low_split = max(entry_day + 25, 30)
        high_split = (delist_day or n_days) - 10
        if n_days > 80 and idx % 7 == 0 and low_split < high_split:
            split_day = int(rng.integers(low_split, high_split))

        div_days: set[int] = set()
        if n_days > 90 and idx % 3 == 0:
            for d in range(entry_day + 63, (delist_day or n_days) - 5, 63):
                div_days.add(d)

        raw_close = s0
        base_vol = float(rng.uniform(200_000.0, 2_000_000.0))
        vol_scale = 1.0

        end_day = delist_day if delist_day is not None else n_days
        for day_i in range(entry_day, end_day):
            dt = dates[day_i]

            if split_day is not None and day_i == split_day:
                factor = 2.0
                raw_close /= factor
                vol_scale *= factor
                action_rows.append(
                    {
                        "symbol": sym,
                        "ex_date": dt,
                        "action_type": "SPLIT",
                        "value": factor,
                    }
                )

            if day_i in div_days:
                div_val = round(raw_close * 0.005, 4)
                if raw_close - div_val > 1.0:
                    raw_close -= div_val
                    action_rows.append(
                        {
                            "symbol": sym,
                            "ex_date": dt,
                            "action_type": "DIVIDEND",
                            "value": div_val,
                        }
                    )

            overnight_ret = float(rng.normal(0.0, sigma * 0.35))
            intraday_ret = float(rng.normal(mu, sigma * 0.90))
            open_p = max(0.5, raw_close * math.exp(overnight_ret))
            close_p = max(0.5, open_p * math.exp(intraday_ret))
            spread = abs(float(rng.normal(0.0, sigma * 0.5)))
            high_p = max(open_p, close_p) * (1.0 + spread)
            low_p = max(0.1, min(open_p, close_p) * max(0.05, 1.0 - spread))
            volume = float(base_vol * vol_scale * rng.uniform(0.6, 1.8))

            bar_rows.append(
                {
                    "symbol": sym,
                    "timestamp": dt,
                    "open": round(open_p, 4),
                    "high": round(high_p, 4),
                    "low": round(low_p, 4),
                    "close": round(close_p, 4),
                    "volume": round(volume, 2),
                    "is_tradable": True,
                }
            )
            uni_rows.append({"timestamp": dt, "symbol": sym})
            raw_close = close_p

        if delist_day is not None:
            action_rows.append(
                {
                    "symbol": sym,
                    "ex_date": dates[delist_day],
                    "action_type": "DELIST",
                    "value": round(max(0.1, raw_close * 0.85), 4),
                }
            )

    bars_df = pl.DataFrame(bar_rows).with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
    universe_df = pl.DataFrame(uni_rows).with_columns(pl.col("timestamp").dt.cast_time_unit("us"))
    if action_rows:
        actions_df = pl.DataFrame(action_rows).with_columns(
            pl.col("ex_date").dt.cast_time_unit("us")
        )
    else:
        actions_df = pl.DataFrame(
            schema={
                "symbol": pl.String,
                "ex_date": pl.Datetime("us", "UTC"),
                "action_type": pl.String,
                "value": pl.Float64,
            }
        )
    return bars_df, universe_df, actions_df


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.2f}%" if math.isfinite(val) else "inf"


def _fmt_ratio(val: float) -> str:
    return f"{val:.3f}" if math.isfinite(val) else "inf"


def _render_report(report: PerformanceReport, elapsed_sec: float) -> None:
    table = Table(title="Backtest Performance Report", show_header=True)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    rows = [
        ("Total Return (Net)", _fmt_pct(report.total_return_net)),
        ("Total Return (Gross)", _fmt_pct(report.total_return_gross)),
        ("CAGR (Net)", _fmt_pct(report.cagr_net)),
        ("CAGR (Gross)", _fmt_pct(report.cagr_gross)),
        ("Annualized Volatility", _fmt_pct(report.annualized_volatility)),
        ("Sharpe Ratio", _fmt_ratio(report.sharpe_ratio)),
        ("Sortino Ratio", _fmt_ratio(report.sortino_ratio)),
        ("Max Drawdown", _fmt_pct(report.max_drawdown)),
        ("Max DD Duration (Days)", str(report.max_drawdown_duration_days)),
        ("Daily VaR (95%)", _fmt_pct(report.var_95)),
        ("Daily Expected Shortfall (95%)", _fmt_pct(report.expected_shortfall_95)),
        ("Annualized Turnover (1-sided)", _fmt_pct(report.annualized_turnover)),
        ("Win Rate", _fmt_pct(report.win_rate)),
        ("Profit Factor", _fmt_ratio(report.profit_factor)),
        ("Total Commission", f"${report.total_commission:,.2f}"),
        ("Total Slippage", f"${report.total_slippage:,.2f}"),
        ("Total Borrow Cost", f"${report.total_borrow_cost:,.2f}"),
        ("Total Dividends (Net)", f"${report.total_dividends:,.2f}"),
        ("Fills / Closed Trades", f"{report.num_fills:,} / {report.num_closed_trades:,}"),
        ("Elapsed Time", f"{elapsed_sec:.3f}s"),
    ]
    for metric, value in rows:
        table.add_row(metric, value)

    console.print(table)


@click.group()
def main() -> None:
    """Event-driven multi-asset financial backtesting CLI."""


@main.command("generate-sample")
@click.option("--output-dir", type=click.Path(path_type=Path), default=Path("data/sample"))
@click.option("--symbols", type=int, default=20, show_default=True)
@click.option("--days", type=int, default=252, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
def generate_sample_cmd(output_dir: Path, symbols: int, days: int, seed: int) -> None:
    """Generate synthetic Parquet bars, point-in-time universe, and corporate actions."""
    output_dir.mkdir(parents=True, exist_ok=True)
    bars_df, universe_df, actions_df = generate_synthetic_dataset(
        n_symbols=symbols,
        n_days=days,
        seed=seed,
    )
    bars_df.write_parquet(output_dir / "bars.parquet")
    universe_df.write_parquet(output_dir / "universe.parquet")
    actions_df.write_parquet(output_dir / "corporate_actions.parquet")

    console.print(
        f"[green]Generated sample dataset in {output_dir}:[/green] "
        f"{bars_df.height:,} bars, {universe_df.height:,} universe rows, "
        f"{actions_df.height:,} corporate actions."
    )


@main.command("run")
@click.option("--bars", type=click.Path(exists=True, path_type=Path), required=True)
@click.option("--universe", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--actions", type=click.Path(exists=True, path_type=Path), default=None)
@click.option("--strategy", type=str, default="ma_cross", show_default=True)
@click.option("--fast-window", type=int, default=10, show_default=True)
@click.option("--slow-window", type=int, default=30, show_default=True)
@click.option("--capital", type=float, default=100_000.0, show_default=True)
@click.option("--max-position", type=float, default=0.05, show_default=True)
@click.option("--max-leverage", type=float, default=1.0, show_default=True)
@click.option("--allow-short/--long-only", default=False, show_default=True)
@click.option("--commission-bps", type=float, default=2.0, show_default=True)
@click.option("--slippage-bps", type=float, default=5.0, show_default=True)
@click.option("--spread-bps", type=float, default=2.0, show_default=True)
@click.option("--max-participation", type=float, default=0.10, show_default=True)
@click.option("--borrow-rate", type=float, default=0.02, show_default=True)
@click.option("--start-date", type=str, default=None, help="ISO date (YYYY-MM-DD)")
@click.option("--end-date", type=str, default=None, help="ISO date (YYYY-MM-DD)")
@click.option("--output-dir", type=click.Path(path_type=Path), default=None)
def run_cmd(
    bars: Path,
    universe: Path | None,
    actions: Path | None,
    strategy: str,
    fast_window: int,
    slow_window: int,
    capital: float,
    max_position: float,
    max_leverage: float,
    allow_short: bool,
    commission_bps: float,
    slippage_bps: float,
    spread_bps: float,
    max_participation: float,
    borrow_rate: float,
    start_date: str | None,
    end_date: str | None,
    output_dir: Path | None,
) -> None:
    """Run an event-driven backtest from Parquet files and print a performance report."""
    t0 = time.perf_counter()

    feed = ParquetDataFeed.from_parquet(
        bars_path=bars,
        universe_path=universe,
        corporate_actions_path=actions,
        start_date=_parse_iso_utc(start_date),
        end_date=_parse_iso_utc(end_date),
    )
    strat = _load_strategy(
        spec=strategy,
        fast_window=fast_window,
        slow_window=slow_window,
        target_weight=max_position,
        allow_short=allow_short,
    )
    limits = RiskLimits(
        max_position_pct_nav=max_position,
        max_gross_leverage=max_leverage,
        max_net_leverage=max_leverage,
        allow_short=allow_short,
        annual_borrow_rate=borrow_rate,
    )
    portfolio = StandardPortfolio(initial_capital=capital, risk_limits=limits, integer_shares=True)
    execution = SimulatedExecutionEngine(
        slippage_model=FixedBpsSlippage(spread_bps=spread_bps, slippage_bps=slippage_bps),
        commission_model=BpsCommission(commission_bps=commission_bps),
        max_volume_participation=max_participation if max_participation > 0 else None,
        integer_shares=True,
    )

    engine = BacktestEngine(
        data_feed=feed,
        strategy=strat,
        portfolio=portfolio,
        execution=execution,
    )
    result = engine.run()
    report = StandardMetricsEngine().compute(result)
    elapsed = time.perf_counter() - t0

    _render_report(report, elapsed)

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        equity_curve_frame(result).write_parquet(output_dir / "equity_curve.parquet")
        fills_frame(result).write_parquet(output_dir / "fills.parquet")
        closed_trades_frame(result).write_parquet(output_dir / "closed_trades.parquet")
        (output_dir / "report.json").write_text(
            json.dumps(report_to_dict(report), indent=2),
            encoding="utf-8",
        )
        console.print(f"[green]Exported artifacts to {output_dir}[/green]")


@main.command("benchmark")
@click.option("--symbols", type=int, default=100, show_default=True)
@click.option("--days", type=int, default=500, show_default=True)
@click.option("--seed", type=int, default=7, show_default=True)
def benchmark_cmd(symbols: int, days: int, seed: int) -> None:
    """Benchmark feed ingestion and event-loop throughput for profiling."""
    t_gen0 = time.perf_counter()
    bars_df, universe_df, actions_df = generate_synthetic_dataset(
        n_symbols=symbols,
        n_days=days,
        seed=seed,
    )
    t_gen = time.perf_counter() - t_gen0

    t_feed0 = time.perf_counter()
    feed = ParquetDataFeed(
        bars_df=bars_df,
        universe_df=universe_df,
        corporate_actions_df=actions_df,
    )
    t_feed = time.perf_counter() - t_feed0

    strat = _load_strategy(
        spec="ma_cross",
        fast_window=10,
        slow_window=30,
        target_weight=0.05,
        allow_short=False,
    )
    portfolio = StandardPortfolio(
        initial_capital=1_000_000.0,
        risk_limits=RiskLimits(max_position_pct_nav=0.05, allow_short=False),
    )
    execution = SimulatedExecutionEngine(
        slippage_model=FixedBpsSlippage(spread_bps=2.0, slippage_bps=5.0),
        commission_model=BpsCommission(commission_bps=2.0),
        max_volume_participation=0.10,
        integer_shares=True,
    )

    t_run0 = time.perf_counter()
    engine = BacktestEngine(feed, strat, portfolio, execution)
    result = engine.run()
    StandardMetricsEngine().compute(result)
    t_run = time.perf_counter() - t_run0

    total_bars = bars_df.height
    bars_per_sec = total_bars / t_run if t_run > 0 else 0.0

    table = Table(title=f"Benchmark ({symbols} symbols x {days} days)", show_header=True)
    table.add_column("Stage", style="bold cyan")
    table.add_column("Measurement", justify="right")
    table.add_row("Total Bars", f"{total_bars:,}")
    table.add_row("Synthetic Data Generation", f"{t_gen:.3f}s")
    table.add_row("DataFeed Indexing", f"{t_feed:.3f}s")
    table.add_row("Event Loop + Metrics", f"{t_run:.3f}s")
    table.add_row("Throughput", f"{bars_per_sec:,.0f} bars/sec")
    table.add_row(
        "Events (Mkt/Sig/Ord/Fill)",
        f"{engine.market_events_processed:,} / {engine.signal_events_processed:,} / "
        f"{engine.order_events_processed:,} / {engine.fill_events_processed:,}",
    )
    console.print(table)


if __name__ == "__main__":
    main()