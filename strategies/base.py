from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from backtester.events import MarketEvent, PortfolioSnapshot, SignalEvent
from backtester.interfaces import PointInTimeView


class BaseStrategy(ABC):
    """Abstract base class for user strategies decoupled from the engine core."""

    def __init__(self, strategy_id: str) -> None:
        if not strategy_id:
            raise ValueError("strategy_id must be non-empty.")
        self._strategy_id = strategy_id

    @property
    def strategy_id(self) -> str:
        return self._strategy_id

    @abstractmethod
    def on_market(
        self,
        event: MarketEvent,
        data: PointInTimeView,
        portfolio: PortfolioSnapshot,
    ) -> Sequence[SignalEvent]:
        """Generate signals strictly from information available up to event.timestamp."""
        raise NotImplementedError