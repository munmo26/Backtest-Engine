from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from backtester.data import ParquetDataFeed
from backtester.events import (
    MarketEvent,
    PortfolioSnapshot,
    RiskLimits,
    SignalDirection,
    SignalEvent,
)
from backtester.execution import (
    BpsCommission,
    FixedBpsSlippage,
    SimulatedExecutionEngine,
    ZeroCommission,
    ZeroSlippage,
)
from backtester.interfaces import PointInTimeView
from backtester.portfolio import StandardPortfolio
from backtester.runner import BacktestEngine
from strategies.base import BaseStrategy


def _make_dates(n: int, start: datetime | None = None) -> list[datetime]:
    base = start or datetime(2024, 1, 2, tzinfo=UTC)
    return [base + timedelta(days=i) for i in range(n)]


class _ScriptedStrategy(BaseStrategy):
    """Emits predetermined signals keyed by day index."""

    def __init__(
        self, schedule: dict[int, list[tuple[str, SignalDirection, float | None]]]
    ) -> None:
        super().__init__(strategy_id="scripted")
        self._schedule = schedule
        self._day = 0

    def on_market(
        self,
        event: MarketEvent,
        data: PointInTimeView,
        portfolio: PortfolioSnapshot,
    ) -> Sequence[SignalEvent]:
        specs = self._schedule.get(self._day, [])
        self._day += 1
        return [
            SignalEvent(
                timestamp=event.timestamp,
                strategy_id=self.strategy_id,
                symbol=sym,
                direction=direction,
                target_weight=weight,
            )
            for sym, direction, weight in specs
        ]


def test_buy_and_hold_zero_friction_matches_asset_return() -> None:
    dates = _make_dates(6)
    opens = [100.0, 100.0, 105.0, 110.0, 108.0, 120.0]
    closes = [100.0, 105.0, 110.0, 108.0, 120.0, 125.0]
    bars_df = pl.DataFrame(
        {
            "symbol": ["AAPL"] * len(dates),
            "timestamp": dates,
            "open": opens,
            "high": [max(o, c) + 1.0 for o, c in zip(opens, closes, strict=True)],
            "low": [min(o, c) - 1.0 for o, c in zip(opens, closes, strict=True)],
            "close": closes,
            "volume": [1_000_000.0] * len(dates),
        }
    )

    feed = ParquetDataFeed(bars_df=bars_df)
    strategy = _ScriptedStrategy({0: [("AAPL", SignalDirection.LONG, 1.0)]})
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(
            max_position_pct_nav=1.0,
            max_gross_leverage=1.0,
            allow_short=False,
        ),
        integer_shares=False,
    )
    execution = SimulatedExecutionEngine(
        slippage_model=ZeroSlippage(),
        commission_model=ZeroCommission(),
    )

    result = BacktestEngine(feed, strategy, portfolio, execution).run()

    assert len(result.fills) == 1
    assert result.fills[0].timestamp == dates[1]
    assert result.fills[0].fill_price == pytest.approx(100.0)
    assert result.snapshots[-1].cash == pytest.approx(0.0, abs=1e-9)

    expected_return = closes[-1] / opens[1] - 1.0
    actual_return = result.snapshots[-1].nav / result.initial_capital - 1.0
    assert actual_return == pytest.approx(expected_return, rel=1e-12)
    assert result.snapshots[-1].nav == pytest.approx(125_000.0, abs=1e-9)


def test_commission_and_slippage_exact_deduction() -> None:
    dates = _make_dates(4)
    # Day 0: signal LONG (close=100 -> 100 shares at 10% weight of 100k)
    # Day 1: fills BUY 100 at Open=100 + 10bps slippage (100.10), comm = 5bps
    # Day 1 close: signal FLAT
    # Day 2: fills SELL 100 at Open=110 - 10bps slippage (109.89), comm = 5bps
    bars_df = pl.DataFrame(
        {
            "symbol": ["MSFT"] * 4,
            "timestamp": dates,
            "open": [100.0, 100.0, 110.0, 110.0],
            "high": [101.0, 102.0, 112.0, 111.0],
            "low": [99.0, 99.0, 109.0, 109.0],
            "close": [100.0, 101.0, 110.0, 110.0],
            "volume": [100_000.0] * 4,
        }
    )

    feed = ParquetDataFeed(bars_df=bars_df)
    strategy = _ScriptedStrategy(
        {
            0: [("MSFT", SignalDirection.LONG, 0.10)],
            1: [("MSFT", SignalDirection.FLAT, 0.0)],
        }
    )
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(max_position_pct_nav=0.10, allow_short=False),
        integer_shares=True,
    )
    execution = SimulatedExecutionEngine(
        slippage_model=FixedBpsSlippage(spread_bps=0.0, slippage_bps=10.0),
        commission_model=BpsCommission(commission_bps=5.0),
    )

    result = BacktestEngine(feed, strategy, portfolio, execution).run()

    buy_price = 100.0 * 1.001
    sell_price = 110.0 * 0.999
    buy_comm = 100.0 * buy_price * 0.0005
    sell_comm = 100.0 * sell_price * 0.0005
    buy_slip = 100.0 * (buy_price - 100.0)
    sell_slip = 100.0 * (110.0 - sell_price)

    expected_nav = 100_000.0 + 100.0 * (sell_price - buy_price) - (buy_comm + sell_comm)
    final_snap = result.snapshots[-1]

    assert final_snap.positions == {}
    assert final_snap.cash == pytest.approx(expected_nav, abs=1e-8)
    assert final_snap.nav == pytest.approx(expected_nav, abs=1e-8)
    assert final_snap.cum_commission == pytest.approx(buy_comm + sell_comm, abs=1e-8)
    assert final_snap.cum_slippage == pytest.approx(buy_slip + sell_slip, abs=1e-8)
    assert len(result.closed_trades) == 1
    assert result.closed_trades[0].net_pnl == pytest.approx(expected_nav - 100_000.0, abs=1e-8)


def test_short_selling_borrow_cost_and_flip_invariants() -> None:
    dates = _make_dates(5)
    # Day 0: emit SHORT 50% -> sells 500 shares on Day 1 at Open=100 (Close=90 -> profit)
    # Day 2: emit LONG 50% (flip!) -> buys to close short & open long on Day 3 at Open=90
    bars_df = pl.DataFrame(
        {
            "symbol": ["TSLA"] * 5,
            "timestamp": dates,
            "open": [100.0, 100.0, 90.0, 90.0, 95.0],
            "high": [101.0, 101.0, 92.0, 95.0, 96.0],
            "low": [99.0, 89.0, 88.0, 89.0, 94.0],
            "close": [100.0, 90.0, 90.0, 95.0, 95.0],
            "volume": [500_000.0] * 5,
        }
    )

    annual_borrow_rate = 0.0504  # 0.0504 / 252 = 0.0002 daily
    feed = ParquetDataFeed(bars_df=bars_df)
    strategy = _ScriptedStrategy(
        {
            0: [("TSLA", SignalDirection.SHORT, -0.50)],
            2: [("TSLA", SignalDirection.LONG, 0.50)],
        }
    )
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(
            max_position_pct_nav=0.50,
            max_gross_leverage=1.0,
            allow_short=True,
            annual_borrow_rate=annual_borrow_rate,
        ),
        integer_shares=True,
        trading_days_per_year=252,
    )
    execution = SimulatedExecutionEngine()

    result = BacktestEngine(feed, strategy, portfolio, execution).run()

    # Short held at EOD on Day 1 and Day 2: short_mv = -45,000 each day.
    expected_daily_borrow = 45_000.0 * (annual_borrow_rate / 252.0)
    expected_total_borrow = 2.0 * expected_daily_borrow

    assert result.snapshots[1].short_market_value == pytest.approx(-45_000.0)
    assert result.snapshots[2].cum_borrow_cost == pytest.approx(expected_total_borrow, abs=1e-9)
    # Flipped to LONG on Day 3:
    assert result.snapshots[3].positions["TSLA"].quantity > 0
    assert result.snapshots[3].short_market_value == pytest.approx(0.0)
    assert result.snapshots[4].cum_borrow_cost == pytest.approx(expected_total_borrow, abs=1e-9)
    assert len(result.closed_trades) == 1
    assert result.closed_trades[0].direction is SignalDirection.SHORT
    assert result.closed_trades[0].gross_pnl == pytest.approx(500.0 * (100.0 - 90.0), abs=1e-9)


def test_corporate_actions_split_dividend_and_delist() -> None:
    dates = _make_dates(5)
    # Day 0: Buy signal -> fills Day 1 at Open=100 (500 shares, cost 50,000, cash 50,000)
    # Day 2: 2-for-1 SPLIT (raw price halves from 100 to 50 -> qty becomes 1000, NAV unchanged)
    # Day 3: $2.00 DIVIDEND (raw price drops from 50 to 48 -> cash +2000, MV -2000 -> NAV unchanged)
    # Day 4: DELIST at $45.00 (position settled to cash, realized PnL = 1000*(45-50) = -5000)
    bars_df = pl.DataFrame(
        {
            "symbol": ["XYZ"] * 4,
            "timestamp": dates[:4],
            "open": [100.0, 100.0, 50.0, 48.0],
            "high": [100.0, 100.0, 50.0, 48.0],
            "low": [100.0, 100.0, 50.0, 48.0],
            "close": [100.0, 100.0, 50.0, 48.0],
            "volume": [100_000.0] * 4,
        }
    )
    actions_df = pl.DataFrame(
        {
            "symbol": ["XYZ", "XYZ", "XYZ"],
            "ex_date": [dates[2], dates[3], dates[4]],
            "action_type": ["SPLIT", "DIVIDEND", "DELIST"],
            "value": [2.0, 2.0, 45.0],
        }
    )

    feed = ParquetDataFeed(bars_df=bars_df, corporate_actions_df=actions_df)
    strategy = _ScriptedStrategy({0: [("XYZ", SignalDirection.LONG, 0.50)]})
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(max_position_pct_nav=0.50, allow_short=False),
        integer_shares=True,
    )
    execution = SimulatedExecutionEngine()

    result = BacktestEngine(feed, strategy, portfolio, execution).run()

    # Split day: shares doubled, NAV completely continuous at 100,000.
    snap_split = result.snapshots[2]
    assert snap_split.positions["XYZ"].quantity == pytest.approx(1000.0)
    assert snap_split.positions["XYZ"].avg_entry_price == pytest.approx(50.0)
    assert snap_split.nav == pytest.approx(100_000.0, abs=1e-9)

    # Dividend day: $2 * 1000 = $2000 credited, MV dropped by $2000 -> NAV continuous at 100,000.
    snap_div = result.snapshots[3]
    assert snap_div.cum_dividends == pytest.approx(2_000.0, abs=1e-9)
    assert snap_div.cash == pytest.approx(52_000.0, abs=1e-9)
    assert snap_div.nav == pytest.approx(100_000.0, abs=1e-9)

    # Delist day: position closed at $45 -> cash = 52,000 + 45,000 = 97,000.
    snap_delist = result.snapshots[4]
    assert snap_delist.positions == {}
    assert snap_delist.cash == pytest.approx(97_000.0, abs=1e-9)
    assert snap_delist.nav == pytest.approx(97_000.0, abs=1e-9)
    assert len(result.closed_trades) == 1
    assert result.closed_trades[0].exit_price == pytest.approx(45.0)


def test_short_position_pays_dividend_in_lieu() -> None:
    dates = _make_dates(3)
    bars_df = pl.DataFrame(
        {
            "symbol": ["DIVS"] * 3,
            "timestamp": dates,
            "open": [100.0, 100.0, 95.0],
            "high": [100.0, 100.0, 95.0],
            "low": [100.0, 100.0, 95.0],
            "close": [100.0, 100.0, 95.0],
            "volume": [100_000.0] * 3,
        }
    )
    actions_df = pl.DataFrame(
        {
            "symbol": ["DIVS"],
            "ex_date": [dates[2]],
            "action_type": ["DIVIDEND"],
            "value": [5.0],
        }
    )

    feed = ParquetDataFeed(bars_df=bars_df, corporate_actions_df=actions_df)
    strategy = _ScriptedStrategy({0: [("DIVS", SignalDirection.SHORT, -0.50)]})
    portfolio = StandardPortfolio(
        initial_capital=100_000.0,
        risk_limits=RiskLimits(
            max_position_pct_nav=0.50,
            allow_short=True,
            annual_borrow_rate=0.0,
        ),
        integer_shares=True,
    )
    result = BacktestEngine(feed, strategy, portfolio, SimulatedExecutionEngine()).run()

    # Price dropped by $5 (short gain +2500), dividend-in-lieu paid (-2500) -> NAV flat at 100k.
    assert result.snapshots[2].cum_dividends == pytest.approx(-2_500.0, abs=1e-9)
    assert result.snapshots[2].nav == pytest.approx(100_000.0, abs=1e-9)


def test_risk_limits_pro_rata_scaling_and_universe_filter() -> None:
    dates = _make_dates(3)
    # 3 symbols each requesting 50% weight -> total 150%, capped to 100% gross leverage pro-rata.
    # Symbol 'Z_OUT' is NOT in active_universe on Day 0 so it must be blocked.
    rows = []
    for dt in dates:
        for sym in ("AAA", "BBB", "CCC", "Z_OUT"):
            rows.append(
                {
                    "symbol": sym,
                    "timestamp": dt,
                    "open": 100.0,
                    "high": 100.0,
                    "low": 100.0,
                    "close": 100.0,
                    "volume": 100_000.0,
                }
            )
    bars_df = pl.DataFrame(rows)
    uni_rows = [
        {"timestamp": dt, "symbol": sym}
        for dt in dates
        for sym in ("AAA", "BBB", "CCC")
    ]
    universe_df = pl.DataFrame(uni_rows)

    feed = ParquetDataFeed(bars_df=bars_df, universe_df=universe_df)
    strategy = _ScriptedStrategy(
        {
            0: [
                ("AAA", SignalDirection.LONG, 0.50),
                ("BBB", SignalDirection.LONG, 0.50),
                ("CCC", SignalDirection.LONG, 0.50),
                ("Z_OUT", SignalDirection.LONG, 0.50),
            ]
        }
    )
    portfolio = StandardPortfolio(
        initial_capital=90_000.0,
        risk_limits=RiskLimits(
            max_position_pct_nav=0.50,
            max_gross_leverage=1.0,
            allow_short=False,
        ),
        integer_shares=True,
    )
    result = BacktestEngine(feed, strategy, portfolio, SimulatedExecutionEngine()).run()

    pos = result.snapshots[1].positions
    assert "Z_OUT" not in pos
    # Each of AAA, BBB, CCC scaled identically to 1/3 of 90,000 = 30,000 -> 300 shares each.
    assert pos["AAA"].quantity == pytest.approx(300.0)
    assert pos["BBB"].quantity == pytest.approx(300.0)
    assert pos["CCC"].quantity == pytest.approx(300.0)
    assert result.snapshots[1].leverage == pytest.approx(1.0, abs=1e-9)