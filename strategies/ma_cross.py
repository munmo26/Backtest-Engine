from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from backtester.events import (
    MarketEvent,
    PortfolioSnapshot,
    SignalDirection,
    SignalEvent,
)
from backtester.interfaces import PointInTimeView
from strategies.base import BaseStrategy


class MovingAverageCrossStrategy(BaseStrategy):
    """
    Reference moving-average crossover strategy strictly consuming PointInTimeView.
    Exists for verification, demos, and CLI smoke tests—decoupled from the engine core.
    """

    def __init__(
        self,
        fast_window: int = 10,
        slow_window: int = 30,
        target_weight: float | None = None,
        allow_short: bool = False,
        strategy_id: str = "ma_cross",
    ) -> None:
        super().__init__(strategy_id=strategy_id)
        if fast_window <= 0 or slow_window <= fast_window:
            raise ValueError("Require 0 < fast_window < slow_window.")
        self.fast_window = fast_window
        self.slow_window = slow_window
        self.target_weight = target_weight
        self.allow_short = allow_short

    def on_market(
        self,
        event: MarketEvent,
        data: PointInTimeView,
        portfolio: PortfolioSnapshot,
    ) -> Sequence[SignalEvent]:
        symbols = sorted(event.active_universe)
        if not symbols:
            return []

        hist = data.history(symbols=symbols, lookback=self.slow_window, adjusted=True)
        if hist.is_empty():
            return []

        signals: list[SignalEvent] = []
        grouped = hist.partition_by("symbol", as_dict=True)

        for sym in symbols:
            sub: pl.DataFrame | None = grouped.get((sym,))
            if sub is None or sub.height < self.slow_window:
                continue

            closes = sub["close"].to_list()
            fast_ma = sum(closes[-self.fast_window :]) / self.fast_window
            slow_ma = sum(closes[-self.slow_window :]) / self.slow_window

            pos = portfolio.positions.get(sym)
            cur_qty = pos.quantity if pos is not None else 0.0

            if fast_ma > slow_ma and cur_qty <= 0.0:
                signals.append(
                    SignalEvent(
                        timestamp=event.timestamp,
                        strategy_id=self.strategy_id,
                        symbol=sym,
                        direction=SignalDirection.LONG,
                        target_weight=self.target_weight,
                        strength=1.0,
                    )
                )
            elif fast_ma < slow_ma:
                if self.allow_short and cur_qty >= 0.0:
                    w = -abs(self.target_weight) if self.target_weight is not None else None
                    signals.append(
                        SignalEvent(
                            timestamp=event.timestamp,
                            strategy_id=self.strategy_id,
                            symbol=sym,
                            direction=SignalDirection.SHORT,
                            target_weight=w,
                            strength=1.0,
                        )
                    )
                elif not self.allow_short and cur_qty > 0.0:
                    signals.append(
                        SignalEvent(
                            timestamp=event.timestamp,
                            strategy_id=self.strategy_id,
                            symbol=sym,
                            direction=SignalDirection.FLAT,
                            target_weight=0.0,
                        )
                    )

        return signals