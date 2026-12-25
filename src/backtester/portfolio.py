from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType

from backtester.events import (
    AccountingInvariantError,
    BacktestResult,
    ClosedTrade,
    CorporateAction,
    CorporateActionType,
    FillEvent,
    FillStatus,
    MarketEvent,
    OrderEvent,
    PortfolioSnapshot,
    PositionSnapshot,
    RiskLimits,
    Side,
    SignalDirection,
    SignalEvent,
)

_QTY_EPS = 1e-12


@dataclass(slots=True)
class _Position:
    symbol: str
    quantity: float
    avg_entry_price: float
    entry_timestamp: datetime
    last_price: float
    realized_pnl: float = 0.0
    open_commission: float = 0.0
    open_slippage: float = 0.0

    @property
    def market_value(self) -> float:
        return self.quantity * self.last_price

    @property
    def unrealized_pnl(self) -> float:
        return self.quantity * (self.last_price - self.avg_entry_price)


class StandardPortfolio:
    """
    Double-entry portfolio ledger, risk manager, and order sizer.

    Enforces two accounting invariants on every mark-to-market step:
      1. Balance sheet: cash + sum(position_market_values) == nav
      2. PnL reconciliation:
         initial_capital + realized_pnl + unrealized_pnl + dividends
         - commission - borrow_cost == nav
    """

    def __init__(
        self,
        initial_capital: float,
        risk_limits: RiskLimits | None = None,
        integer_shares: bool = True,
        trading_days_per_year: int = 252,
        invariant_tol: float = 1e-6,
    ) -> None:
        if initial_capital <= 0 or not math.isfinite(initial_capital):
            raise ValueError("initial_capital must be a positive finite number.")
        self._initial_capital = float(initial_capital)
        self._cash = float(initial_capital)
        self._risk = risk_limits or RiskLimits()
        self._integer_shares = integer_shares
        self._trading_days_per_year = trading_days_per_year
        self._invariant_tol = invariant_tol

        self._positions: dict[str, _Position] = {}
        self._fills: list[FillEvent] = []
        self._closed_trades: list[ClosedTrade] = []
        self._snapshots: list[PortfolioSnapshot] = []

        self._total_realized_pnl = 0.0
        self._cum_commission = 0.0
        self._cum_slippage = 0.0
        self._cum_borrow_cost = 0.0
        self._cum_dividends = 0.0
        self._daily_traded_notional = 0.0
        self._order_seq = 0

    def _next_order_id(self) -> str:
        self._order_seq += 1
        return f"ORD-{self._order_seq:08d}"

    def apply_corporate_actions(
        self,
        actions: Sequence[CorporateAction],
        timestamp: datetime,
    ) -> None:
        for action in actions:
            pos = self._positions.get(action.symbol)
            if pos is None or abs(pos.quantity) <= _QTY_EPS:
                continue

            if action.action_type is CorporateActionType.SPLIT:
                factor = action.value
                pos.quantity *= factor
                pos.avg_entry_price /= factor
                pos.last_price /= factor

            elif action.action_type is CorporateActionType.DIVIDEND:
                cash_flow = pos.quantity * action.value
                self._cash += cash_flow
                self._cum_dividends += cash_flow

            elif action.action_type is CorporateActionType.DELIST:
                settlement_price = action.value
                qty = pos.quantity
                abs_qty = abs(qty)
                self._cash += qty * settlement_price

                if qty > 0:
                    realized = abs_qty * (settlement_price - pos.avg_entry_price)
                    direction = SignalDirection.LONG
                else:
                    realized = abs_qty * (pos.avg_entry_price - settlement_price)
                    direction = SignalDirection.SHORT

                self._total_realized_pnl += realized
                self._closed_trades.append(
                    ClosedTrade(
                        symbol=pos.symbol,
                        direction=direction,
                        entry_timestamp=pos.entry_timestamp,
                        exit_timestamp=timestamp,
                        quantity=abs_qty,
                        entry_price=pos.avg_entry_price,
                        exit_price=settlement_price,
                        gross_pnl=realized + pos.open_slippage,
                        commission=pos.open_commission,
                        slippage_cost=pos.open_slippage,
                        net_pnl=realized - pos.open_commission,
                    )
                )
                del self._positions[action.symbol]

    def on_fill(self, fill: FillEvent) -> None:
        self._fills.append(fill)
        if fill.status not in (FillStatus.FILLED, FillStatus.PARTIAL) or fill.filled_quantity <= 0:
            return

        signed_qty = fill.side.sign * fill.filled_quantity
        notional = fill.filled_quantity * fill.fill_price

        self._cash -= signed_qty * fill.fill_price + fill.commission
        self._cum_commission += fill.commission
        self._cum_slippage += fill.slippage_cost
        self._daily_traded_notional += notional

        pos = self._positions.get(fill.symbol)
        if pos is None:
            self._positions[fill.symbol] = _Position(
                symbol=fill.symbol,
                quantity=signed_qty,
                avg_entry_price=fill.fill_price,
                entry_timestamp=fill.timestamp,
                last_price=fill.fill_price,
                open_commission=fill.commission,
                open_slippage=fill.slippage_cost,
            )
            return

        old_qty = pos.quantity
        pos.last_price = fill.fill_price

        # Case 1: Adding to an existing position in the same direction.
        if (old_qty > 0 and signed_qty > 0) or (old_qty < 0 and signed_qty < 0):
            new_qty = old_qty + signed_qty
            pos.avg_entry_price = (
                abs(old_qty) * pos.avg_entry_price + fill.filled_quantity * fill.fill_price
            ) / abs(new_qty)
            pos.quantity = new_qty
            pos.open_commission += fill.commission
            pos.open_slippage += fill.slippage_cost
            return

        # Case 2: Reducing, closing, or flipping direction.
        close_qty = min(abs(old_qty), fill.filled_quantity)
        open_new_qty = fill.filled_quantity - close_qty

        pos_close_frac = close_qty / abs(old_qty)
        fill_close_frac = close_qty / fill.filled_quantity

        entry_comm = pos.open_commission * pos_close_frac
        entry_slip = pos.open_slippage * pos_close_frac
        exit_comm = fill.commission * fill_close_frac
        exit_slip = fill.slippage_cost * fill_close_frac

        if old_qty > 0:
            realized = close_qty * (fill.fill_price - pos.avg_entry_price)
            direction = SignalDirection.LONG
        else:
            realized = close_qty * (pos.avg_entry_price - fill.fill_price)
            direction = SignalDirection.SHORT

        pos.realized_pnl += realized
        self._total_realized_pnl += realized

        trade_comm = entry_comm + exit_comm
        trade_slip = entry_slip + exit_slip
        self._closed_trades.append(
            ClosedTrade(
                symbol=fill.symbol,
                direction=direction,
                entry_timestamp=pos.entry_timestamp,
                exit_timestamp=fill.timestamp,
                quantity=close_qty,
                entry_price=pos.avg_entry_price,
                exit_price=fill.fill_price,
                gross_pnl=realized + trade_slip,
                commission=trade_comm,
                slippage_cost=trade_slip,
                net_pnl=realized - trade_comm,
            )
        )

        new_qty = old_qty + signed_qty
        if abs(new_qty) <= _QTY_EPS:
            del self._positions[fill.symbol]
        elif open_new_qty <= _QTY_EPS:
            pos.quantity = new_qty
            pos.open_commission -= entry_comm
            pos.open_slippage -= entry_slip
        else:
            fill_open_frac = open_new_qty / fill.filled_quantity
            self._positions[fill.symbol] = _Position(
                symbol=fill.symbol,
                quantity=new_qty,
                avg_entry_price=fill.fill_price,
                entry_timestamp=fill.timestamp,
                last_price=fill.fill_price,
                realized_pnl=pos.realized_pnl,
                open_commission=fill.commission * fill_open_frac,
                open_slippage=fill.slippage_cost * fill_open_frac,
            )

    def _compute_exposures(self) -> tuple[float, float, float]:
        long_mv = 0.0
        short_mv = 0.0
        unrealized = 0.0
        for pos in self._positions.values():
            mv = pos.market_value
            if mv >= 0:
                long_mv += mv
            else:
                short_mv += mv
            unrealized += pos.unrealized_pnl
        return long_mv, short_mv, unrealized

    def verify_invariants(self, abs_tol: float | None = None) -> None:
        tol = self._invariant_tol if abs_tol is None else abs_tol
        long_mv, short_mv, total_unrealized = self._compute_exposures()
        nav = self._cash + long_mv + short_mv

        if not math.isfinite(nav):
            raise AccountingInvariantError(f"Non-finite NAV detected: {nav!r}")
        if long_mv < -tol or short_mv > tol:
            raise AccountingInvariantError(
                f"Invalid exposure signs: long_mv={long_mv}, short_mv={short_mv}"
            )

        reconciled_nav = (
            self._initial_capital
            + self._total_realized_pnl
            + total_unrealized
            + self._cum_dividends
            - self._cum_commission
            - self._cum_borrow_cost
        )
        diff = abs(nav - reconciled_nav)
        if diff > tol:
            raise AccountingInvariantError(
                f"Accounting reconciliation failed: nav={nav:.8f}, "
                f"reconciled={reconciled_nav:.8f}, diff={diff:.8e}"
            )

    def mark_to_market(self, event: MarketEvent) -> PortfolioSnapshot:
        for sym, pos in self._positions.items():
            bar = event.bars.get(sym)
            if bar is not None:
                pos.last_price = bar.close

        long_mv, short_mv, _ = self._compute_exposures()
        if short_mv < 0.0 and self._risk.annual_borrow_rate > 0.0:
            daily_borrow = (
                abs(short_mv) * self._risk.annual_borrow_rate / self._trading_days_per_year
            )
            self._cash -= daily_borrow
            self._cum_borrow_cost += daily_borrow

        self.verify_invariants()

        nav = self._cash + long_mv + short_mv
        gross_exposure = long_mv + abs(short_mv)
        net_exposure = long_mv + short_mv
        leverage = (gross_exposure / nav) if nav > _QTY_EPS else 0.0
        daily_turnover = (self._daily_traded_notional / nav) if nav > _QTY_EPS else 0.0

        pos_snaps = {
            sym: PositionSnapshot(
                symbol=pos.symbol,
                quantity=pos.quantity,
                avg_entry_price=pos.avg_entry_price,
                market_price=pos.last_price,
                market_value=pos.market_value,
                unrealized_pnl=pos.unrealized_pnl,
                realized_pnl=pos.realized_pnl,
            )
            for sym, pos in self._positions.items()
        }

        snap = PortfolioSnapshot(
            timestamp=event.timestamp,
            cash=self._cash,
            long_market_value=long_mv,
            short_market_value=short_mv,
            nav=nav,
            gross_exposure=gross_exposure,
            net_exposure=net_exposure,
            leverage=leverage,
            daily_turnover=daily_turnover,
            cum_commission=self._cum_commission,
            cum_slippage=self._cum_slippage,
            cum_borrow_cost=self._cum_borrow_cost,
            cum_dividends=self._cum_dividends,
            positions=MappingProxyType(pos_snaps),
        )
        self._snapshots.append(snap)
        self._daily_traded_notional = 0.0
        return snap

    def generate_orders(
        self,
        signals: Sequence[SignalEvent],
        event: MarketEvent,
    ) -> list[OrderEvent]:
        if not signals:
            return []

        long_mv, short_mv, _ = self._compute_exposures()
        nav = self._cash + long_mv + short_mv
        if nav <= _QTY_EPS:
            return []

        latest_signals: dict[str, SignalEvent] = {}
        for sig in signals:
            latest_signals[sig.symbol] = sig

        # (sig, side, notional, price)
        reducing_specs: list[tuple[SignalEvent, Side, float, float]] = []
        # (sig, side, close_notional, open_notional, price)
        increasing_specs: list[tuple[SignalEvent, Side, float, float, float]] = []

        projected_long_mv = long_mv
        projected_short_mv = short_mv
        projected_cash = self._cash

        for sym, sig in sorted(latest_signals.items()):
            bar = event.bars.get(sym)
            if bar is None or not bar.is_tradable:
                continue

            price = bar.close
            current_pos = self._positions.get(sym)
            current_qty = current_pos.quantity if current_pos is not None else 0.0
            current_val = current_qty * price

            if sig.direction is SignalDirection.FLAT:
                target_weight = 0.0
            elif sig.target_weight is not None:
                target_weight = sig.target_weight
            else:
                sign = 1.0 if sig.direction is SignalDirection.LONG else -1.0
                target_weight = sign * min(abs(sig.strength), 1.0) * self._risk.max_position_pct_nav

            if not self._risk.allow_short and target_weight < 0.0:
                target_weight = 0.0

            max_w = self._risk.max_position_pct_nav
            target_weight = max(-max_w, min(max_w, target_weight))

            target_val = target_weight * nav
            if sym not in event.active_universe and (
                abs(target_val) > abs(current_val) or (current_val * target_val < 0)
            ):
                target_val = 0.0

            delta_val = target_val - current_val
            if abs(delta_val) < self._risk.min_order_notional and abs(target_val) > _QTY_EPS:
                continue
            if abs(delta_val) <= _QTY_EPS:
                continue

            side = Side.BUY if delta_val > 0 else Side.SELL
            is_flip = (current_val > _QTY_EPS and target_val < -_QTY_EPS) or (
                current_val < -_QTY_EPS and target_val > _QTY_EPS
            )
            is_reducing = (
                not is_flip
                and abs(current_val) > _QTY_EPS
                and abs(target_val) < abs(current_val)
            )

            if is_reducing:
                reducing_specs.append((sig, side, abs(delta_val), price))
                if current_val > 0:
                    projected_long_mv += delta_val
                else:
                    projected_short_mv += delta_val
                projected_cash -= delta_val
            elif is_flip:
                # Close portion releases prior exposure; open portion competes for gross cap.
                if current_val > 0:
                    projected_long_mv -= current_val
                else:
                    projected_short_mv -= current_val
                projected_cash += current_val
                increasing_specs.append((sig, side, abs(current_val), abs(target_val), price))
            else:
                increasing_specs.append((sig, side, 0.0, abs(delta_val), price))

        scale = 1.0
        if increasing_specs:
            projected_gross = max(0.0, projected_long_mv) + abs(min(0.0, projected_short_mv))
            max_gross_cap = self._risk.max_gross_leverage * nav
            added_gross = sum(open_notional for _, _, _, open_notional, _ in increasing_specs)

            if added_gross > _QTY_EPS and projected_gross + added_gross > max_gross_cap:
                avail_gross = max(0.0, max_gross_cap - projected_gross)
                scale = min(scale, avail_gross / added_gross)

            if self._risk.max_gross_leverage <= 1.0 and not self._risk.allow_short:
                added_buys = sum(
                    open_notional
                    for _, side, _, open_notional, _ in increasing_specs
                    if side is Side.BUY
                )
                if added_buys > _QTY_EPS and added_buys > max(0.0, projected_cash):
                    scale = min(scale, max(0.0, projected_cash) / added_buys)

        orders: list[OrderEvent] = []

        for sig, side, notional, price in reducing_specs:
            current_pos = self._positions.get(sig.symbol)
            if sig.direction is SignalDirection.FLAT and current_pos is not None:
                qty = abs(current_pos.quantity)
            else:
                qty = notional / price
                if self._integer_shares:
                    qty = float(math.floor(qty))
            if qty <= _QTY_EPS:
                continue
            orders.append(
                OrderEvent(
                    order_id=self._next_order_id(),
                    timestamp=event.timestamp,
                    symbol=sig.symbol,
                    side=side,
                    quantity=qty,
                    order_type=sig.order_type,
                    time_in_force=sig.time_in_force,
                    limit_price=sig.limit_price,
                    stop_price=sig.stop_price,
                    reduce_only=True,
                )
            )

        for sig, side, close_notional, open_notional, price in increasing_specs:
            scaled_open = open_notional * scale
            total_notional = close_notional + scaled_open
            if close_notional <= _QTY_EPS and total_notional < self._risk.min_order_notional:
                continue
            if total_notional <= _QTY_EPS:
                continue

            current_pos = self._positions.get(sig.symbol)
            if close_notional > _QTY_EPS and scaled_open <= _QTY_EPS and current_pos is not None:
                qty = abs(current_pos.quantity)
                reduce_only = True
            else:
                qty = total_notional / price
                if self._integer_shares:
                    qty = float(math.floor(qty))
                reduce_only = False

            if qty <= _QTY_EPS:
                continue
            orders.append(
                OrderEvent(
                    order_id=self._next_order_id(),
                    timestamp=event.timestamp,
                    symbol=sig.symbol,
                    side=side,
                    quantity=qty,
                    order_type=sig.order_type,
                    time_in_force=sig.time_in_force,
                    limit_price=sig.limit_price,
                    stop_price=sig.stop_price,
                    reduce_only=reduce_only,
                )
            )

        return orders

    def snapshot(self) -> PortfolioSnapshot:
        if not self._snapshots:
            raise RuntimeError("No portfolio snapshot exists before the first mark_to_market.")
        return self._snapshots[-1]

    def build_result(self) -> BacktestResult:
        return BacktestResult(
            snapshots=tuple(self._snapshots),
            fills=tuple(self._fills),
            closed_trades=tuple(self._closed_trades),
            initial_capital=self._initial_capital,
        )