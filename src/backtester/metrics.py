from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np
import polars as pl

from backtester.events import BacktestResult, PerformanceReport

_EPS = 1e-12

_EQUITY_SCHEMA: dict[str, pl.DataType] = {
    "timestamp": pl.Datetime("us", "UTC"),
    "cash": pl.Float64,
    "long_market_value": pl.Float64,
    "short_market_value": pl.Float64,
    "nav": pl.Float64,
    "gross_nav": pl.Float64,
    "leverage": pl.Float64,
    "daily_turnover": pl.Float64,
    "cum_commission": pl.Float64,
    "cum_slippage": pl.Float64,
    "cum_borrow_cost": pl.Float64,
    "cum_dividends": pl.Float64,
}

_FILLS_SCHEMA: dict[str, pl.DataType] = {
    "fill_id": pl.String,
    "order_id": pl.String,
    "timestamp": pl.Datetime("us", "UTC"),
    "symbol": pl.String,
    "side": pl.String,
    "filled_quantity": pl.Float64,
    "remaining_quantity": pl.Float64,
    "fill_price": pl.Float64,
    "reference_price": pl.Float64,
    "commission": pl.Float64,
    "slippage_cost": pl.Float64,
    "status": pl.String,
    "reason": pl.String,
}

_CLOSED_TRADES_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "direction": pl.String,
    "entry_timestamp": pl.Datetime("us", "UTC"),
    "exit_timestamp": pl.Datetime("us", "UTC"),
    "quantity": pl.Float64,
    "entry_price": pl.Float64,
    "exit_price": pl.Float64,
    "gross_pnl": pl.Float64,
    "commission": pl.Float64,
    "slippage_cost": pl.Float64,
    "net_pnl": pl.Float64,
}


class StandardMetricsEngine:
    """
    Stateless performance, friction attribution, and tail-risk metrics engine.

    Conventions:
      - Gross NAV uses first-order additive friction add-back:
        gross_nav[t] = nav[t] + cum_commission[t] + cum_slippage[t] + cum_borrow_cost[t]
      - Max drawdown is reported as a non-positive fraction (e.g., -0.20 for -20%).
      - VaR 95% and Expected Shortfall 95% are empirical left-tail daily returns
        at alpha = 0.05, satisfying ES_95 <= VaR_95.
      - Annualized turnover is one-sided: 0.5 * mean(daily_turnover) * trading_days_per_year.
      - Sortino downside deviation is computed across all N periods relative to daily rf.
    """

    def compute(
        self,
        result: BacktestResult,
        risk_free_rate: float = 0.0,
        trading_days_per_year: int = 252,
    ) -> PerformanceReport:
        if trading_days_per_year <= 0:
            raise ValueError("trading_days_per_year must be positive.")

        snaps = result.snapshots
        if not snaps:
            return PerformanceReport(
                total_return_net=0.0,
                total_return_gross=0.0,
                cagr_net=0.0,
                cagr_gross=0.0,
                annualized_volatility=0.0,
                sharpe_ratio=0.0,
                sortino_ratio=0.0,
                max_drawdown=0.0,
                max_drawdown_duration_days=0,
                annualized_turnover=0.0,
                win_rate=0.0,
                profit_factor=0.0,
                var_95=0.0,
                expected_shortfall_95=0.0,
                total_commission=0.0,
                total_slippage=0.0,
                total_borrow_cost=0.0,
                total_dividends=0.0,
                num_fills=len(result.fills),
                num_closed_trades=len(result.closed_trades),
            )

        initial = float(result.initial_capital)
        navs = np.array([s.nav for s in snaps], dtype=np.float64)
        gross_navs = np.array(
            [s.nav + s.cum_commission + s.cum_slippage + s.cum_borrow_cost for s in snaps],
            dtype=np.float64,
        )

        final_nav = float(navs[-1])
        final_gross_nav = float(gross_navs[-1])
        total_return_net = (final_nav / initial) - 1.0
        total_return_gross = (final_gross_nav / initial) - 1.0

        n_periods = len(snaps) - 1
        if n_periods > 0:
            years = n_periods / float(trading_days_per_year)
            cagr_net = (final_nav / initial) ** (1.0 / years) - 1.0 if final_nav > 0.0 else -1.0
            cagr_gross = (
                (final_gross_nav / initial) ** (1.0 / years) - 1.0
                if final_gross_nav > 0.0
                else -1.0
            )
            prev_navs = navs[:-1]
            valid_mask = prev_navs > _EPS
            safe_prev = np.where(valid_mask, prev_navs, 1.0)
            daily_returns = np.where(valid_mask, (navs[1:] / safe_prev) - 1.0, 0.0)
        else:
            cagr_net = 0.0
            cagr_gross = 0.0
            daily_returns = np.array([], dtype=np.float64)

        ann_factor = math.sqrt(float(trading_days_per_year))
        rf_daily = risk_free_rate / float(trading_days_per_year)

        if len(daily_returns) >= 2:
            vol_daily = float(np.std(daily_returns, ddof=1))
            ann_vol = vol_daily * ann_factor

            excess = daily_returns - rf_daily
            mean_excess = float(np.mean(excess))
            std_excess = float(np.std(excess, ddof=1))
            sharpe = (mean_excess / std_excess) * ann_factor if std_excess > _EPS else 0.0

            downside = np.minimum(0.0, excess)
            downside_dev = float(math.sqrt(float(np.mean(downside * downside))))
            if downside_dev > _EPS:
                sortino = (mean_excess / downside_dev) * ann_factor
            elif mean_excess > _EPS:
                sortino = float("inf")
            else:
                sortino = 0.0
        else:
            ann_vol = 0.0
            sharpe = 0.0
            sortino = 0.0

        peak_nav = max(initial, float(navs[0]))
        peak_ts = snaps[0].timestamp
        max_dd = 0.0
        max_dd_days = 0
        for snap in snaps:
            if snap.nav >= peak_nav:
                peak_nav = snap.nav
                peak_ts = snap.timestamp
            else:
                dd = (snap.nav / peak_nav) - 1.0
                if dd < max_dd:
                    max_dd = dd
                dur = (snap.timestamp - peak_ts).days
                if dur > max_dd_days:
                    max_dd_days = dur

        if len(daily_returns) > 0:
            var_95 = float(np.quantile(daily_returns, 0.05))
            tail = daily_returns[daily_returns <= var_95]
            es_95 = float(np.mean(tail)) if len(tail) > 0 else var_95
        else:
            var_95 = 0.0
            es_95 = 0.0

        mean_daily_turnover = float(np.mean([s.daily_turnover for s in snaps]))
        ann_turnover = 0.5 * mean_daily_turnover * float(trading_days_per_year)

        trades = result.closed_trades
        if trades:
            wins = [t.net_pnl for t in trades if t.net_pnl > 0.0]
            losses = [t.net_pnl for t in trades if t.net_pnl < 0.0]
            win_rate = len(wins) / len(trades)
            gross_profit = sum(wins)
            gross_loss = abs(sum(losses))
            if gross_loss > _EPS:
                profit_factor = gross_profit / gross_loss
            elif gross_profit > _EPS:
                profit_factor = float("inf")
            else:
                profit_factor = 0.0
        else:
            win_rate = 0.0
            profit_factor = 0.0

        last = snaps[-1]
        return PerformanceReport(
            total_return_net=total_return_net,
            total_return_gross=total_return_gross,
            cagr_net=cagr_net,
            cagr_gross=cagr_gross,
            annualized_volatility=ann_vol,
            sharpe_ratio=sharpe,
            sortino_ratio=sortino,
            max_drawdown=max_dd,
            max_drawdown_duration_days=max_dd_days,
            annualized_turnover=ann_turnover,
            win_rate=win_rate,
            profit_factor=profit_factor,
            var_95=var_95,
            expected_shortfall_95=es_95,
            total_commission=last.cum_commission,
            total_slippage=last.cum_slippage,
            total_borrow_cost=last.cum_borrow_cost,
            total_dividends=last.cum_dividends,
            num_fills=len(result.fills),
            num_closed_trades=len(trades),
        )


def equity_curve_frame(result: BacktestResult) -> pl.DataFrame:
    """Export daily portfolio equity, exposures, and cumulative costs as a Polars DataFrame."""
    if not result.snapshots:
        return pl.DataFrame(schema=_EQUITY_SCHEMA)

    return pl.DataFrame(
        {
            "timestamp": [s.timestamp for s in result.snapshots],
            "cash": [float(s.cash) for s in result.snapshots],
            "long_market_value": [float(s.long_market_value) for s in result.snapshots],
            "short_market_value": [float(s.short_market_value) for s in result.snapshots],
            "nav": [float(s.nav) for s in result.snapshots],
            "gross_nav": [
                float(s.nav + s.cum_commission + s.cum_slippage + s.cum_borrow_cost)
                for s in result.snapshots
            ],
            "leverage": [float(s.leverage) for s in result.snapshots],
            "daily_turnover": [float(s.daily_turnover) for s in result.snapshots],
            "cum_commission": [float(s.cum_commission) for s in result.snapshots],
            "cum_slippage": [float(s.cum_slippage) for s in result.snapshots],
            "cum_borrow_cost": [float(s.cum_borrow_cost) for s in result.snapshots],
            "cum_dividends": [float(s.cum_dividends) for s in result.snapshots],
        },
        schema=_EQUITY_SCHEMA,
    )


def fills_frame(result: BacktestResult) -> pl.DataFrame:
    """Export execution fills ledger as a Polars DataFrame."""
    if not result.fills:
        return pl.DataFrame(schema=_FILLS_SCHEMA)

    return pl.DataFrame(
        {
            "fill_id": [f.fill_id for f in result.fills],
            "order_id": [f.order_id for f in result.fills],
            "timestamp": [f.timestamp for f in result.fills],
            "symbol": [f.symbol for f in result.fills],
            "side": [str(f.side) for f in result.fills],
            "filled_quantity": [float(f.filled_quantity) for f in result.fills],
            "remaining_quantity": [float(f.remaining_quantity) for f in result.fills],
            "fill_price": [float(f.fill_price) for f in result.fills],
            "reference_price": [float(f.reference_price) for f in result.fills],
            "commission": [float(f.commission) for f in result.fills],
            "slippage_cost": [float(f.slippage_cost) for f in result.fills],
            "status": [str(f.status) for f in result.fills],
            "reason": [f.reason for f in result.fills],
        },
        schema=_FILLS_SCHEMA,
    )


def closed_trades_frame(result: BacktestResult) -> pl.DataFrame:
    """Export realized round-trip trade legs as a Polars DataFrame."""
    if not result.closed_trades:
        return pl.DataFrame(schema=_CLOSED_TRADES_SCHEMA)

    return pl.DataFrame(
        {
            "symbol": [t.symbol for t in result.closed_trades],
            "direction": [str(t.direction) for t in result.closed_trades],
            "entry_timestamp": [t.entry_timestamp for t in result.closed_trades],
            "exit_timestamp": [t.exit_timestamp for t in result.closed_trades],
            "quantity": [float(t.quantity) for t in result.closed_trades],
            "entry_price": [float(t.entry_price) for t in result.closed_trades],
            "exit_price": [float(t.exit_price) for t in result.closed_trades],
            "gross_pnl": [float(t.gross_pnl) for t in result.closed_trades],
            "commission": [float(t.commission) for t in result.closed_trades],
            "slippage_cost": [float(t.slippage_cost) for t in result.closed_trades],
            "net_pnl": [float(t.net_pnl) for t in result.closed_trades],
        },
        schema=_CLOSED_TRADES_SCHEMA,
    )


def report_to_dict(report: PerformanceReport) -> dict[str, float | int | None]:
    """Convert PerformanceReport into a strict JSON-serializable dictionary."""
    raw = asdict(report)
    return {
        k: (None if isinstance(v, float) and not math.isfinite(v) else v)
        for k, v in raw.items()
    }