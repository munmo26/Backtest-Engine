from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from backtester.events import (
    Bar,
    CorporateAction,
    CorporateActionType,
    FillStatus,
    MarketEvent,
    OrderEvent,
    OrderType,
    Side,
    TimeInForce,
)
from backtester.execution import (
    BpsCommission,
    FixedBpsSlippage,
    PerShareCommission,
    SimulatedExecutionEngine,
)


def _bar(
    sym: str,
    dt: datetime,
    o: float,
    h: float,
    low: float,
    c: float,
    vol: float = 10_000.0,
    is_tradable: bool = True,
) -> Bar:
    return Bar(
        symbol=sym,
        timestamp=dt,
        open=o,
        high=h,
        low=low,
        close=c,
        volume=vol,
        is_tradable=is_tradable,
    )


def test_same_timestamp_order_cannot_fill() -> None:
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    engine = SimulatedExecutionEngine()
    order = OrderEvent(
        order_id="O1",
        timestamp=t0,
        symbol="AAPL",
        side=Side.BUY,
        quantity=10.0,
        order_type=OrderType.MARKET,
    )
    engine.submit_orders([order])
    event_t0 = MarketEvent(
        timestamp=t0,
        bars={"AAPL": _bar("AAPL", t0, 100, 102, 99, 101)},
        active_universe=frozenset({"AAPL"}),
    )

    assert engine.process_market(event_t0) == []
    assert len(engine.open_orders) == 1


def test_limit_and_stop_order_trigger_and_pricing() -> None:
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    engine = SimulatedExecutionEngine(
        slippage_model=FixedBpsSlippage(spread_bps=10.0, slippage_bps=10.0),
        commission_model=PerShareCommission(per_share=0.01, min_commission=1.0),
    )

    # Buy Limit at 95 -> should fill at 95 (never worse than limit price, even with slippage model).
    buy_limit = OrderEvent(
        order_id="L1",
        timestamp=t0,
        symbol="AAPL",
        side=Side.BUY,
        quantity=50.0,
        order_type=OrderType.LIMIT,
        limit_price=95.0,
    )
    # Sell Stop at 96 -> bar low is 94 <= 96, open is 100 -> triggers at 96, slipped adversely.
    sell_stop = OrderEvent(
        order_id="S1",
        timestamp=t0,
        symbol="AAPL",
        side=Side.SELL,
        quantity=50.0,
        order_type=OrderType.STOP,
        stop_price=96.0,
    )
    # Unfilled Buy Limit at 90 (DAY) -> expires.
    buy_limit_miss = OrderEvent(
        order_id="L2",
        timestamp=t0,
        symbol="AAPL",
        side=Side.BUY,
        quantity=10.0,
        order_type=OrderType.LIMIT,
        limit_price=90.0,
        time_in_force=TimeInForce.DAY,
    )

    engine.submit_orders([buy_limit, sell_stop, buy_limit_miss])
    ev = MarketEvent(
        timestamp=t1,
        bars={"AAPL": _bar("AAPL", t1, 100.0, 101.0, 94.0, 98.0)},
        active_universe=frozenset({"AAPL"}),
    )
    fills = {f.order_id: f for f in engine.process_market(ev)}

    assert fills["L1"].status is FillStatus.FILLED
    assert fills["L1"].fill_price == pytest.approx(95.0)
    assert fills["L1"].commission == pytest.approx(1.0)  # min_commission applies (50*0.01 < 1.0)

    # Stop sell impact = (10/2 + 10) bps = 15 bps adverse -> 96 * (1 - 0.0015)
    assert fills["S1"].status is FillStatus.FILLED
    assert fills["S1"].reference_price == pytest.approx(96.0)
    assert fills["S1"].fill_price == pytest.approx(96.0 * (1.0 - 0.0015))

    assert fills["L2"].status is FillStatus.EXPIRED
    assert len(engine.open_orders) == 0


def test_volume_participation_cap_partial_fill_gtc_and_day() -> None:
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    t2 = t0 + timedelta(days=2)

    engine = SimulatedExecutionEngine(
        commission_model=BpsCommission(commission_bps=10.0),
        max_volume_participation=0.10,
        integer_shares=True,
    )
    gtc_order = OrderEvent(
        order_id="GTC1",
        timestamp=t0,
        symbol="SMALL",
        side=Side.BUY,
        quantity=250.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.GTC,
    )
    day_order = OrderEvent(
        order_id="DAY1",
        timestamp=t0,
        symbol="TINY",
        side=Side.BUY,
        quantity=250.0,
        order_type=OrderType.MARKET,
        time_in_force=TimeInForce.DAY,
    )
    engine.submit_orders([gtc_order, day_order])

    # Volume = 1000 -> 10% cap = 100 shares/day.
    ev1 = MarketEvent(
        timestamp=t1,
        bars={
            "SMALL": _bar("SMALL", t1, 10.0, 10.5, 9.5, 10.2, vol=1000.0),
            "TINY": _bar("TINY", t1, 10.0, 10.5, 9.5, 10.2, vol=1000.0),
        },
        active_universe=frozenset({"SMALL", "TINY"}),
    )
    fills1 = {f.order_id: f for f in engine.process_market(ev1)}
    assert fills1["GTC1"].status is FillStatus.PARTIAL
    assert fills1["GTC1"].filled_quantity == pytest.approx(100.0)
    assert fills1["GTC1"].remaining_quantity == pytest.approx(150.0)
    assert fills1["DAY1"].status is FillStatus.PARTIAL
    assert fills1["DAY1"].filled_quantity == pytest.approx(100.0)
    # DAY remainder dropped; GTC remainder carried forward.
    assert [o.order_id for o in engine.open_orders] == ["GTC1"]

    ev2 = MarketEvent(
        timestamp=t2,
        bars={"SMALL": _bar("SMALL", t2, 10.5, 11.0, 10.0, 10.8, vol=2000.0)},
        active_universe=frozenset({"SMALL"}),
    )
    fills2 = engine.process_market(ev2)
    assert len(fills2) == 1
    assert fills2[0].status is FillStatus.FILLED
    assert fills2[0].filled_quantity == pytest.approx(150.0)
    assert fills2[0].remaining_quantity == pytest.approx(0.0)
    assert engine.open_orders == ()


def test_open_gtc_orders_adjusted_on_split_and_cancelled_on_delist() -> None:
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    engine = SimulatedExecutionEngine(integer_shares=True)
    engine.submit_orders(
        [
            OrderEvent(
                order_id="O_SPLIT",
                timestamp=t0,
                symbol="AAA",
                side=Side.BUY,
                quantity=10.0,
                order_type=OrderType.LIMIT,
                limit_price=200.0,
                time_in_force=TimeInForce.GTC,
            ),
            OrderEvent(
                order_id="O_DELIST",
                timestamp=t0,
                symbol="BBB",
                side=Side.BUY,
                quantity=10.0,
                order_type=OrderType.LIMIT,
                limit_price=50.0,
                time_in_force=TimeInForce.GTC,
            ),
        ]
    )

    engine.adjust_open_orders(
        [
            CorporateAction("AAA", t1, CorporateActionType.SPLIT, 4.0),
            CorporateAction("BBB", t1, CorporateActionType.DELIST, 0.0),
        ]
    )

    assert len(engine.open_orders) == 1
    adj = engine.open_orders[0]
    assert adj.order_id == "O_SPLIT"
    assert adj.quantity == pytest.approx(40.0)
    assert adj.limit_price == pytest.approx(50.0)


def test_halted_bar_expires_day_and_retains_gtc() -> None:
    t0 = datetime(2024, 1, 2, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    engine = SimulatedExecutionEngine()
    engine.submit_orders(
        [
            OrderEvent("D1", t0, "HALT", Side.BUY, 10.0, OrderType.MARKET, TimeInForce.DAY),
            OrderEvent("G1", t0, "HALT", Side.BUY, 10.0, OrderType.MARKET, TimeInForce.GTC),
        ]
    )

    ev = MarketEvent(
        timestamp=t1,
        bars={"HALT": _bar("HALT", t1, 50.0, 50.0, 50.0, 50.0, vol=0.0, is_tradable=False)},
        active_universe=frozenset({"HALT"}),
    )
    fills = engine.process_market(ev)

    assert len(fills) == 1
    assert fills[0].order_id == "D1"
    assert fills[0].status is FillStatus.EXPIRED
    assert [o.order_id for o in engine.open_orders] == ["G1"]