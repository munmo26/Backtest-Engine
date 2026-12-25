from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from backtester.events import (
    Bar,
    CorporateAction,
    CorporateActionType,
    FillEvent,
    FillStatus,
    MarketEvent,
    OrderEvent,
    OrderType,
    Side,
    TimeInForce,
)
from backtester.interfaces import CommissionModel, SlippageModel


def _determine_reference_price(order: OrderEvent, bar: Bar) -> float | None:
    """
    Determine raw pre-slippage fill reference price from OHLC bounds.
    Returns None if the order condition is not triggered/filled on this bar.
    """
    if order.order_type is OrderType.MARKET:
        return bar.open

    if order.order_type is OrderType.LIMIT:
        assert order.limit_price is not None
        if order.side is Side.BUY:
            if bar.low <= order.limit_price:
                return min(bar.open, order.limit_price)
            return None
        if bar.high >= order.limit_price:
            return max(bar.open, order.limit_price)
        return None

    if order.order_type is OrderType.STOP:
        assert order.stop_price is not None
        if order.side is Side.BUY:
            if bar.high >= order.stop_price:
                return max(bar.open, order.stop_price)
            return None
        if bar.low <= order.stop_price:
            return min(bar.open, order.stop_price)
        return None

    if order.order_type is OrderType.STOP_LIMIT:
        assert order.stop_price is not None and order.limit_price is not None
        if order.side is Side.BUY:
            if bar.high < order.stop_price:
                return None
            trigger_price = max(bar.open, order.stop_price)
            if trigger_price <= order.limit_price:
                return trigger_price
            if bar.low <= order.limit_price:
                return order.limit_price
            return None
        if bar.low > order.stop_price:
            return None
        trigger_price = min(bar.open, order.stop_price)
        if trigger_price >= order.limit_price:
            return trigger_price
        if bar.high >= order.limit_price:
            return order.limit_price
        return None

    raise ValueError(f"Unsupported order_type: {order.order_type}")


class ZeroSlippage:
    def execution_price(
        self,
        order: OrderEvent,
        bar: Bar,
        fill_qty: float,
    ) -> tuple[float, float]:
        ref = _determine_reference_price(order, bar)
        if ref is None:
            raise ValueError("Cannot price an untriggered order.")
        return ref, ref


class FixedBpsSlippage:
    """Adverse execution slippage combining half bid-ask spread and market impact in bps."""

    def __init__(self, spread_bps: float = 0.0, slippage_bps: float = 0.0) -> None:
        if spread_bps < 0 or slippage_bps < 0:
            raise ValueError("spread_bps and slippage_bps cannot be negative.")
        self.spread_bps = spread_bps
        self.slippage_bps = slippage_bps

    def execution_price(
        self,
        order: OrderEvent,
        bar: Bar,
        fill_qty: float,
    ) -> tuple[float, float]:
        ref = _determine_reference_price(order, bar)
        if ref is None:
            raise ValueError("Cannot price an untriggered order.")

        # Limit orders cannot execute worse than their stated limit price.
        if order.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT):
            return ref, ref

        impact_frac = (self.spread_bps * 0.5 + self.slippage_bps) / 10_000.0
        if order.side is Side.BUY:
            fill_price = ref * (1.0 + impact_frac)
        else:
            fill_price = max(1e-9, ref * (1.0 - impact_frac))
        return ref, fill_price


class ZeroCommission:
    def calculate(self, order: OrderEvent, fill_qty: float, fill_price: float) -> float:
        return 0.0


class BpsCommission:
    """Percentage-of-notional commission (in basis points) with optional minimum per fill."""

    def __init__(self, commission_bps: float = 0.0, min_commission: float = 0.0) -> None:
        if commission_bps < 0 or min_commission < 0:
            raise ValueError("Commission parameters cannot be negative.")
        self.commission_bps = commission_bps
        self.min_commission = min_commission

    def calculate(self, order: OrderEvent, fill_qty: float, fill_price: float) -> float:
        if fill_qty <= 0:
            return 0.0
        raw = fill_qty * fill_price * (self.commission_bps / 10_000.0)
        return max(self.min_commission, raw)


class PerShareCommission:
    """Fixed fee per share with optional minimum per fill."""

    def __init__(self, per_share: float = 0.005, min_commission: float = 1.0) -> None:
        if per_share < 0 or min_commission < 0:
            raise ValueError("Commission parameters cannot be negative.")
        self.per_share = per_share
        self.min_commission = min_commission

    def calculate(self, order: OrderEvent, fill_qty: float, fill_price: float) -> float:
        if fill_qty <= 0:
            return 0.0
        return max(self.min_commission, fill_qty * self.per_share)


class SimulatedExecutionEngine:
    """
    Simulated broker enforcing strict causal execution (order.timestamp < event.timestamp),
    daily volume participation limits, corporate action order adjustments, and TIF rules.
    """

    def __init__(
        self,
        slippage_model: SlippageModel | None = None,
        commission_model: CommissionModel | None = None,
        max_volume_participation: float | None = None,
        integer_shares: bool = False,
    ) -> None:
        if max_volume_participation is not None and not (0.0 < max_volume_participation <= 1.0):
            raise ValueError("max_volume_participation must be in (0, 1] or None.")
        self._slippage: SlippageModel = slippage_model or ZeroSlippage()
        self._commission: CommissionModel = commission_model or ZeroCommission()
        self._max_participation = max_volume_participation
        self._integer_shares = integer_shares
        self._open_orders: list[OrderEvent] = []
        self._fill_seq = 0

    @property
    def open_orders(self) -> tuple[OrderEvent, ...]:
        return tuple(self._open_orders)

    def _next_fill_id(self) -> str:
        self._fill_seq += 1
        return f"FILL-{self._fill_seq:08d}"

    def submit_orders(self, orders: Sequence[OrderEvent]) -> None:
        self._open_orders.extend(orders)

    def adjust_open_orders(self, actions: Sequence[CorporateAction]) -> None:
        if not actions or not self._open_orders:
            return

        splits: dict[str, float] = {}
        delisted: set[str] = set()
        for action in actions:
            if action.action_type is CorporateActionType.SPLIT:
                splits[action.symbol] = splits.get(action.symbol, 1.0) * action.value
            elif action.action_type is CorporateActionType.DELIST:
                delisted.add(action.symbol)

        updated: list[OrderEvent] = []
        for order in self._open_orders:
            if order.symbol in delisted:
                continue
            factor = splits.get(order.symbol)
            if factor is not None:
                new_qty = order.quantity * factor
                if self._integer_shares:
                    new_qty = float(math.floor(new_qty))
                if new_qty <= 0:
                    continue
                new_limit = order.limit_price / factor if order.limit_price is not None else None
                new_stop = order.stop_price / factor if order.stop_price is not None else None
                order = OrderEvent(
                    order_id=order.order_id,
                    timestamp=order.timestamp,
                    symbol=order.symbol,
                    side=order.side,
                    quantity=new_qty,
                    order_type=order.order_type,
                    time_in_force=order.time_in_force,
                    limit_price=new_limit,
                    stop_price=new_stop,
                    reduce_only=order.reduce_only,
                )
            updated.append(order)
        self._open_orders = updated

    def process_market(self, event: MarketEvent) -> list[FillEvent]:
        if not self._open_orders:
            return []

        fills: list[FillEvent] = []
        remaining_orders: list[OrderEvent] = []
        used_volume: dict[str, float] = defaultdict(float)

        for order in self._open_orders:
            # Structural anti-lookahead guard: an order emitted at t cannot fill at <= t.
            if order.timestamp >= event.timestamp:
                remaining_orders.append(order)
                continue

            bar = event.bars.get(order.symbol)
            if bar is None or not bar.is_tradable or bar.volume <= 0.0:
                if order.time_in_force is TimeInForce.GTC:
                    remaining_orders.append(order)
                else:
                    fills.append(
                        FillEvent(
                            fill_id=self._next_fill_id(),
                            order_id=order.order_id,
                            timestamp=event.timestamp,
                            symbol=order.symbol,
                            side=order.side,
                            filled_quantity=0.0,
                            remaining_quantity=order.quantity,
                            fill_price=0.0,
                            reference_price=0.0,
                            commission=0.0,
                            slippage_cost=0.0,
                            status=FillStatus.EXPIRED,
                            reason="Bar missing, halted, or zero volume.",
                        )
                    )
                continue

            ref_check = _determine_reference_price(order, bar)
            if ref_check is None:
                if order.time_in_force is TimeInForce.GTC:
                    remaining_orders.append(order)
                else:
                    fills.append(
                        FillEvent(
                            fill_id=self._next_fill_id(),
                            order_id=order.order_id,
                            timestamp=event.timestamp,
                            symbol=order.symbol,
                            side=order.side,
                            filled_quantity=0.0,
                            remaining_quantity=order.quantity,
                            fill_price=0.0,
                            reference_price=0.0,
                            commission=0.0,
                            slippage_cost=0.0,
                            status=FillStatus.EXPIRED,
                            reason="Limit/stop trigger condition not met.",
                        )
                    )
                continue

            if self._max_participation is not None:
                bar_cap = bar.volume * self._max_participation
                avail_qty = max(0.0, bar_cap - used_volume[order.symbol])
                fill_qty = min(order.quantity, avail_qty)
                if self._integer_shares:
                    fill_qty = float(math.floor(fill_qty))
            else:
                fill_qty = order.quantity

            if fill_qty <= 0.0:
                if order.time_in_force is TimeInForce.GTC:
                    remaining_orders.append(order)
                else:
                    fills.append(
                        FillEvent(
                            fill_id=self._next_fill_id(),
                            order_id=order.order_id,
                            timestamp=event.timestamp,
                            symbol=order.symbol,
                            side=order.side,
                            filled_quantity=0.0,
                            remaining_quantity=order.quantity,
                            fill_price=0.0,
                            reference_price=0.0,
                            commission=0.0,
                            slippage_cost=0.0,
                            status=FillStatus.EXPIRED,
                            reason="Volume participation cap exhausted.",
                        )
                    )
                continue

            used_volume[order.symbol] += fill_qty
            ref_price, fill_price = self._slippage.execution_price(order, bar, fill_qty)
            commission = self._commission.calculate(order, fill_qty, fill_price)
            slippage_cost = abs(fill_price - ref_price) * fill_qty
            rem_qty = max(0.0, order.quantity - fill_qty)

            if rem_qty <= 1e-12:
                rem_qty = 0.0
                status = FillStatus.FILLED
            else:
                status = FillStatus.PARTIAL
                if order.time_in_force is TimeInForce.GTC:
                    remaining_orders.append(
                        OrderEvent(
                            order_id=order.order_id,
                            timestamp=order.timestamp,
                            symbol=order.symbol,
                            side=order.side,
                            quantity=rem_qty,
                            order_type=order.order_type,
                            time_in_force=order.time_in_force,
                            limit_price=order.limit_price,
                            stop_price=order.stop_price,
                            reduce_only=order.reduce_only,
                        )
                    )

            fills.append(
                FillEvent(
                    fill_id=self._next_fill_id(),
                    order_id=order.order_id,
                    timestamp=event.timestamp,
                    symbol=order.symbol,
                    side=order.side,
                    filled_quantity=fill_qty,
                    remaining_quantity=rem_qty,
                    fill_price=fill_price,
                    reference_price=ref_price,
                    commission=commission,
                    slippage_cost=slippage_cost,
                    status=status,
                )
            )

        self._open_orders = remaining_orders
        return fills