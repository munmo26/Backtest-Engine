from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType

_EMPTY_METADATA: Mapping[str, float | str] = MappingProxyType({})


class AccountingInvariantError(RuntimeError):
    """Raised when Cash + Market Value of Positions != NAV beyond tolerance."""


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1


class SignalDirection(StrEnum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"
    STOP_LIMIT = "STOP_LIMIT"


class TimeInForce(StrEnum):
    DAY = "DAY"
    GTC = "GTC"


class FillStatus(StrEnum):
    FILLED = "FILLED"
    PARTIAL = "PARTIAL"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class CorporateActionType(StrEnum):
    SPLIT = "SPLIT"
    DIVIDEND = "DIVIDEND"
    DELIST = "DELIST"


def _require_tz_aware(dt: datetime, field_name: str) -> None:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware (UTC recommended).")


def _require_finite(value: float, field_name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")


@dataclass(frozen=True, slots=True)
class Bar:
    """Raw (unadjusted) OHLCV bar used for execution, valuation, and liquidity checks."""

    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_tradable: bool = True

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("Bar.symbol cannot be empty.")
        _require_tz_aware(self.timestamp, "Bar.timestamp")
        for name, val in (
            ("open", self.open),
            ("high", self.high),
            ("low", self.low),
            ("close", self.close),
            ("volume", self.volume),
        ):
            _require_finite(val, f"Bar.{name}")

        if self.open <= 0 or self.high <= 0 or self.low <= 0 or self.close <= 0:
            raise ValueError(f"OHLC prices must be positive for {self.symbol}.")
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise ValueError(f"Inconsistent OHLC bounds for {self.symbol} at {self.timestamp}.")
        if self.volume < 0:
            raise ValueError(f"Bar.volume cannot be negative for {self.symbol}.")


@dataclass(frozen=True, slots=True)
class CorporateAction:
    """Corporate action applied pre-open on ex_date."""

    symbol: str
    ex_date: datetime
    action_type: CorporateActionType
    value: float

    def __post_init__(self) -> None:
        if not self.symbol:
            raise ValueError("CorporateAction.symbol cannot be empty.")
        _require_tz_aware(self.ex_date, "CorporateAction.ex_date")
        _require_finite(self.value, "CorporateAction.value")

        if self.action_type is CorporateActionType.SPLIT and self.value <= 0:
            raise ValueError("Split factor must be strictly positive.")
        if self.action_type is CorporateActionType.DIVIDEND and self.value < 0:
            raise ValueError("Dividend per share cannot be negative.")
        if self.action_type is CorporateActionType.DELIST and self.value < 0:
            raise ValueError("Delist settlement price cannot be negative.")


@dataclass(frozen=True, slots=True)
class MarketEvent:
    """Cross-sectional market snapshot at timestamp t (strictly no t+1 data)."""

    timestamp: datetime
    bars: Mapping[str, Bar]
    active_universe: frozenset[str]
    corporate_actions: tuple[CorporateAction, ...] = ()

    def __post_init__(self) -> None:
        _require_tz_aware(self.timestamp, "MarketEvent.timestamp")


@dataclass(frozen=True, slots=True)
class SignalEvent:
    """Strategy output decoupled from cash, sizing, and risk rules."""

    timestamp: datetime
    strategy_id: str
    symbol: str
    direction: SignalDirection
    target_weight: float | None = None
    strength: float = 1.0
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    time_in_force: TimeInForce = TimeInForce.DAY
    metadata: Mapping[str, float | str] = _EMPTY_METADATA

    def __post_init__(self) -> None:
        _require_tz_aware(self.timestamp, "SignalEvent.timestamp")
        if not self.strategy_id or not self.symbol:
            raise ValueError("SignalEvent.strategy_id and symbol must be non-empty.")
        _require_finite(self.strength, "SignalEvent.strength")
        if self.target_weight is not None:
            _require_finite(self.target_weight, "SignalEvent.target_weight")
        if self.direction is SignalDirection.FLAT and self.target_weight not in (None, 0.0):
            raise ValueError("FLAT signal must have target_weight of 0.0 or None.")
        if (
            self.direction is SignalDirection.LONG
            and self.target_weight is not None
            and self.target_weight < 0
        ):
            raise ValueError("LONG signal cannot have a negative target_weight.")
        if (
            self.direction is SignalDirection.SHORT
            and self.target_weight is not None
            and self.target_weight > 0
        ):
            raise ValueError("SHORT signal cannot have a positive target_weight.")


@dataclass(frozen=True, slots=True)
class OrderEvent:
    """Risk-checked, sized order emitted at t for execution strictly at > t."""

    order_id: str
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    order_type: OrderType
    time_in_force: TimeInForce = TimeInForce.DAY
    limit_price: float | None = None
    stop_price: float | None = None
    reduce_only: bool = False

    def __post_init__(self) -> None:
        _require_tz_aware(self.timestamp, "OrderEvent.timestamp")
        if not self.order_id or not self.symbol:
            raise ValueError("OrderEvent.order_id and symbol must be non-empty.")
        _require_finite(self.quantity, "OrderEvent.quantity")
        if self.quantity <= 0:
            raise ValueError("OrderEvent.quantity must be strictly positive.")
        if self.order_type in (OrderType.LIMIT, OrderType.STOP_LIMIT) and (
            self.limit_price is None or self.limit_price <= 0
        ):
            raise ValueError(f"{self.order_type} requires a positive limit_price.")
        if self.order_type in (OrderType.STOP, OrderType.STOP_LIMIT) and (
            self.stop_price is None or self.stop_price <= 0
        ):
            raise ValueError(f"{self.order_type} requires a positive stop_price.")


@dataclass(frozen=True, slots=True)
class FillEvent:
    """Broker execution report containing both raw reference and slipped fill prices."""

    fill_id: str
    order_id: str
    timestamp: datetime
    symbol: str
    side: Side
    filled_quantity: float
    remaining_quantity: float
    fill_price: float
    reference_price: float
    commission: float
    slippage_cost: float
    status: FillStatus
    reason: str = ""

    def __post_init__(self) -> None:
        _require_tz_aware(self.timestamp, "FillEvent.timestamp")
        for name, val in (
            ("filled_quantity", self.filled_quantity),
            ("remaining_quantity", self.remaining_quantity),
            ("fill_price", self.fill_price),
            ("reference_price", self.reference_price),
            ("commission", self.commission),
            ("slippage_cost", self.slippage_cost),
        ):
            _require_finite(val, f"FillEvent.{name}")
            if val < 0:
                raise ValueError(f"FillEvent.{name} cannot be negative.")


@dataclass(frozen=True, slots=True)
class PositionSnapshot:
    symbol: str
    quantity: float
    avg_entry_price: float
    market_price: float
    market_value: float
    unrealized_pnl: float
    realized_pnl: float


@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    timestamp: datetime
    cash: float
    long_market_value: float
    short_market_value: float
    nav: float
    gross_exposure: float
    net_exposure: float
    leverage: float
    daily_turnover: float
    cum_commission: float
    cum_slippage: float
    cum_borrow_cost: float
    cum_dividends: float
    positions: Mapping[str, PositionSnapshot]


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_position_pct_nav: float = 0.05
    max_gross_leverage: float = 1.0
    max_net_leverage: float = 1.0
    allow_short: bool = True
    annual_borrow_rate: float = 0.02
    min_order_notional: float = 10.0

    def __post_init__(self) -> None:
        if not (0.0 < self.max_position_pct_nav <= 1.0):
            raise ValueError("max_position_pct_nav must be in (0, 1].")
        if self.max_gross_leverage <= 0 or self.max_net_leverage <= 0:
            raise ValueError("Leverage limits must be positive.")
        if self.annual_borrow_rate < 0 or self.min_order_notional < 0:
            raise ValueError("Borrow rate and min_order_notional cannot be negative.")


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """Realized trade leg created whenever a position is reduced, closed, or delisted."""

    symbol: str
    direction: SignalDirection
    entry_timestamp: datetime
    exit_timestamp: datetime
    quantity: float
    entry_price: float
    exit_price: float
    gross_pnl: float
    commission: float
    slippage_cost: float
    net_pnl: float


@dataclass(frozen=True, slots=True)
class BacktestResult:
    snapshots: tuple[PortfolioSnapshot, ...]
    fills: tuple[FillEvent, ...]
    closed_trades: tuple[ClosedTrade, ...]
    initial_capital: float


@dataclass(frozen=True, slots=True)
class PerformanceReport:
    total_return_net: float
    total_return_gross: float
    cagr_net: float
    cagr_gross: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    annualized_turnover: float
    win_rate: float
    profit_factor: float
    var_95: float
    expected_shortfall_95: float
    total_commission: float
    total_slippage: float
    total_borrow_cost: float
    total_dividends: float
    num_fills: int
    num_closed_trades: int