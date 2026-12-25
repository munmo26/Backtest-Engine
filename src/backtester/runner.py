from __future__ import annotations

from collections import deque

from backtester.events import (
    BacktestResult,
    FillEvent,
    OrderEvent,
    SignalEvent,
)
from backtester.interfaces import (
    DataFeed,
    ExecutionEngine,
    Portfolio,
    Strategy,
)


class BacktestEngine:
    """
    Deterministic 5-phase event-driven simulation loop:
        1. Pre-open corporate actions (portfolio + open order adjustments)
        2. Execution of prior pending orders on bar t -> FillEvent queue -> Portfolio
        3. End-of-day mark-to-market, borrow cost accrual, and invariant checks
        4. Strategy evaluation strictly on data <= t -> SignalEvent queue
        5. Batch risk sizing -> OrderEvent queue -> Execution pending book (for >= t+1)
    """

    def __init__(
        self,
        data_feed: DataFeed,
        strategy: Strategy,
        portfolio: Portfolio,
        execution: ExecutionEngine,
    ) -> None:
        self._data_feed = data_feed
        self._strategy = strategy
        self._portfolio = portfolio
        self._execution = execution

        self.market_events_processed = 0
        self.fill_events_processed = 0
        self.signal_events_processed = 0
        self.order_events_processed = 0

    def run(self) -> BacktestResult:
        fill_queue: deque[FillEvent] = deque()
        signal_queue: deque[SignalEvent] = deque()
        order_queue: deque[OrderEvent] = deque()

        for market_event in self._data_feed:
            self.market_events_processed += 1

            # Phase 1: Pre-open corporate actions.
            if market_event.corporate_actions:
                self._portfolio.apply_corporate_actions(
                    market_event.corporate_actions,
                    market_event.timestamp,
                )
                self._execution.adjust_open_orders(market_event.corporate_actions)

            # Phase 2: Fill eligible open orders (strictly order.timestamp < t).
            fills = self._execution.process_market(market_event)
            fill_queue.extend(fills)
            while fill_queue:
                fill = fill_queue.popleft()
                self._portfolio.on_fill(fill)
                self.fill_events_processed += 1

            # Phase 3: End-of-day valuation, short borrow cost, and accounting invariants.
            snapshot = self._portfolio.mark_to_market(market_event)

            # Phase 4: Cross-sectional strategy decision strictly on data <= t.
            signals = self._strategy.on_market(
                market_event,
                self._data_feed.view,
                snapshot,
            )
            signal_queue.extend(signals)

            batch_signals: list[SignalEvent] = []
            while signal_queue:
                batch_signals.append(signal_queue.popleft())
                self.signal_events_processed += 1

            # Phase 5: Risk-checked order generation & submission for t+1 onward.
            if batch_signals:
                orders = self._portfolio.generate_orders(batch_signals, market_event)
                order_queue.extend(orders)
                batch_orders: list[OrderEvent] = []
                while order_queue:
                    batch_orders.append(order_queue.popleft())
                    self.order_events_processed += 1
                if batch_orders:
                    self._execution.submit_orders(batch_orders)

        return self._portfolio.build_result()