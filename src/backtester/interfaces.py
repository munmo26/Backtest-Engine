from __future__ import annotations

from collections.abc import Iterator, Sequence
from datetime import datetime
from typing import Protocol

import numpy as np
import polars as pl

from backtester.events import (
    BacktestResult,
    Bar,
    CorporateAction,
    FillEvent,
    MarketEvent,
    OrderEvent,
    PerformanceReport,
    PortfolioSnapshot,
    SignalEvent,
)


class PointInTimeView(Protocol):
    """Read-only historical view strictly bounded to timestamp <= current_timestamp."""

    @property
    def current_timestamp(self) -> datetime: ...

    def active_universe(self) -> frozenset[str]: ...

    def latest_bar(self, symbol: str) -> Bar | None: ...

    def window(
        self,
        symbol: str,
        field: str,
        lookback: int,
        adjusted: bool = True,
    ) -> np.ndarray: ...

    def history(
        self,
        symbols: Sequence[str],
        lookback: int,
        adjusted: bool = True,
    ) -> pl.DataFrame: ...


class DataFeed(Protocol):
    def __iter__(self) -> Iterator[MarketEvent]: ...

    @property
    def view(self) -> PointInTimeView: ...


class Strategy(Protocol):
    @property
    def strategy_id(self) -> str: ...

    def on_market(
        self,
        event: MarketEvent,
        data: PointInTimeView,
        portfolio: PortfolioSnapshot,
    ) -> Sequence[SignalEvent]: ...


class Portfolio(Protocol):
    def apply_corporate_actions(
        self,
        actions: Sequence[CorporateAction],
        timestamp: datetime,
    ) -> None: ...

    def on_fill(self, fill: FillEvent) -> None: ...

    def mark_to_market(self, event: MarketEvent) -> PortfolioSnapshot: ...

    def generate_orders(
        self,
        signals: Sequence[SignalEvent],
        event: MarketEvent,
    ) -> list[OrderEvent]: ...

    def verify_invariants(self, abs_tol: float = 1e-6) -> None: ...

    def snapshot(self) -> PortfolioSnapshot: ...

    def build_result(self) -> BacktestResult: ...


class SlippageModel(Protocol):
    def execution_price(
        self,
        order: OrderEvent,
        bar: Bar,
        fill_qty: float,
    ) -> tuple[float, float]:
        """Return (reference_price, fill_price) before and after spread/slippage."""
        ...


class CommissionModel(Protocol):
    def calculate(
        self,
        order: OrderEvent,
        fill_qty: float,
        fill_price: float,
    ) -> float: ...


class ExecutionEngine(Protocol):
    def submit_orders(self, orders: Sequence[OrderEvent]) -> None: ...

    def adjust_open_orders(self, actions: Sequence[CorporateAction]) -> None: ...

    def process_market(self, event: MarketEvent) -> list[FillEvent]: ...


class MetricsEngine(Protocol):
    def compute(
        self,
        result: BacktestResult,
        risk_free_rate: float = 0.0,
        trading_days_per_year: int = 252,
    ) -> PerformanceReport: ...