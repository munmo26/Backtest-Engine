from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import duckdb
import polars as pl

from backtester.events import (
    Bar,
    CorporateAction,
    CorporateActionType,
    MarketEvent,
)

_ObservedAction = tuple[datetime, CorporateActionType, float, float]

HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "symbol": pl.String,
    "timestamp": pl.Datetime("us", "UTC"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}


def _to_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _normalize_timestamp_col(df: pl.DataFrame, col: str) -> pl.DataFrame:
    dtype = df.schema[col]
    if isinstance(dtype, pl.Datetime):
        if dtype.time_zone is None:
            return df.with_columns(
                pl.col(col).dt.replace_time_zone("UTC").dt.cast_time_unit("us")
            )
        return df.with_columns(
            pl.col(col).dt.convert_time_zone("UTC").dt.cast_time_unit("us")
        )
    return df.with_columns(
        pl.col(col).cast(pl.Datetime("us")).dt.replace_time_zone("UTC")
    )


def _duckdb_to_polars(cur: duckdb.DuckDBPyConnection) -> pl.DataFrame:
    """Convert a DuckDB execution cursor to Polars across DuckDB 1.x/2.x without pyarrow."""
    if hasattr(cur, "pl"):
        return cur.pl()
    if hasattr(cur, "fetch_polars"):
        return cur.fetch_polars()
    if hasattr(cur, "__arrow_c_stream__"):
        return pl.from_arrow(cur)

    cols = [desc[0] for desc in (cur.description or ())]
    rows = cur.fetchall()
    if not rows:
        return pl.DataFrame({c: [] for c in cols})
    return pl.DataFrame(rows, schema=cols, orient="row", strict=False)


class PointInTimeDataView:
    """Append-only historical view that physically holds only bars with timestamp <= t."""

    def __init__(self) -> None:
        self._current_timestamp: datetime | None = None
        self._active_universe: frozenset[str] = frozenset()
        self._latest_bars: dict[str, Bar] = {}
        self._history_by_symbol: dict[str, list[Bar]] = defaultdict(list)
        self._observed_actions: dict[str, list[_ObservedAction]] = defaultdict(list)

    def _advance(
        self,
        timestamp: datetime,
        bars: dict[str, Bar],
        active_universe: frozenset[str],
        actions: tuple[CorporateAction, ...],
    ) -> None:
        self._current_timestamp = timestamp
        self._active_universe = active_universe

        for action in actions:
            prev_bar = self._latest_bars.get(action.symbol)
            prev_close = prev_bar.close if prev_bar is not None else 0.0
            self._observed_actions[action.symbol].append(
                (action.ex_date, action.action_type, action.value, prev_close)
            )

        for sym, bar in bars.items():
            self._latest_bars[sym] = bar
            self._history_by_symbol[sym].append(bar)

    @property
    def current_timestamp(self) -> datetime:
        if self._current_timestamp is None:
            raise RuntimeError("DataFeed has not started iterating yet.")
        return self._current_timestamp

    def active_universe(self) -> frozenset[str]:
        return self._active_universe

    def latest_bar(self, symbol: str) -> Bar | None:
        return self._latest_bars.get(symbol)

    def history(
        self,
        symbols: Sequence[str],
        lookback: int,
        adjusted: bool = True,
    ) -> pl.DataFrame:
        if lookback <= 0:
            raise ValueError("lookback must be a positive integer.")

        rows_sym: list[str] = []
        rows_ts: list[datetime] = []
        rows_o: list[float] = []
        rows_h: list[float] = []
        rows_l: list[float] = []
        rows_c: list[float] = []
        rows_v: list[float] = []

        for sym in symbols:
            bars = self._history_by_symbol.get(sym)
            if not bars:
                continue
            window = bars[-lookback:]
            actions = self._observed_actions.get(sym) if adjusted else None

            if not actions:
                for b in window:
                    rows_sym.append(sym)
                    rows_ts.append(b.timestamp)
                    rows_o.append(b.open)
                    rows_h.append(b.high)
                    rows_l.append(b.low)
                    rows_c.append(b.close)
                    rows_v.append(b.volume)
                continue

            for b in window:
                price_factor = 1.0
                vol_factor = 1.0
                for ex_date, action_type, value, prev_close in actions:
                    if ex_date > b.timestamp:
                        if action_type is CorporateActionType.SPLIT:
                            price_factor /= value
                            vol_factor *= value
                        elif action_type is CorporateActionType.DIVIDEND and prev_close > 0.0:
                            div_factor = max(0.0, 1.0 - (value / prev_close))
                            price_factor *= div_factor

                rows_sym.append(sym)
                rows_ts.append(b.timestamp)
                rows_o.append(b.open * price_factor)
                rows_h.append(b.high * price_factor)
                rows_l.append(b.low * price_factor)
                rows_c.append(b.close * price_factor)
                rows_v.append(b.volume * vol_factor)

        if not rows_sym:
            return pl.DataFrame(schema=HISTORY_SCHEMA)

        return pl.DataFrame(
            {
                "symbol": rows_sym,
                "timestamp": rows_ts,
                "open": rows_o,
                "high": rows_h,
                "low": rows_l,
                "close": rows_c,
                "volume": rows_v,
            },
            schema=HISTORY_SCHEMA,
        )


class ParquetDataFeed:
    """
    Chronological, point-in-time market data feed backed by Polars and DuckDB.

    Required bars_df columns:
        symbol, timestamp, open, high, low, close, volume
    Optional bars_df column:
        is_tradable (bool, defaults to True)
    Optional universe_df columns:
        timestamp, symbol
    Optional corporate_actions_df columns:
        symbol, ex_date, action_type (SPLIT|DIVIDEND|DELIST), value
    """

    REQUIRED_BAR_COLS = frozenset(
        {"symbol", "timestamp", "open", "high", "low", "close", "volume"}
    )

    def __init__(
        self,
        bars_df: pl.DataFrame,
        universe_df: pl.DataFrame | None = None,
        corporate_actions_df: pl.DataFrame | None = None,
    ) -> None:
        missing = self.REQUIRED_BAR_COLS - set(bars_df.columns)
        if missing:
            raise ValueError(f"bars_df is missing required columns: {sorted(missing)}")

        bars_norm = _normalize_timestamp_col(bars_df, "timestamp")
        if "is_tradable" not in bars_norm.columns:
            bars_norm = bars_norm.with_columns(pl.lit(True).alias("is_tradable"))

        bars_norm = bars_norm.select(
            [
                pl.col("symbol").cast(pl.String),
                pl.col("timestamp"),
                pl.col("open").cast(pl.Float64),
                pl.col("high").cast(pl.Float64),
                pl.col("low").cast(pl.Float64),
                pl.col("close").cast(pl.Float64),
                pl.col("volume").cast(pl.Float64),
                pl.col("is_tradable").cast(pl.Boolean),
            ]
        ).sort(["timestamp", "symbol"])

        self._bars_by_ts: dict[datetime, dict[str, Bar]] = {}
        for row in bars_norm.iter_rows(named=True):
            ts = _to_utc(row["timestamp"])
            sym = row["symbol"]
            bar = Bar(
                symbol=sym,
                timestamp=ts,
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
                is_tradable=bool(row["is_tradable"]),
            )
            bucket = self._bars_by_ts.setdefault(ts, {})
            if sym in bucket:
                raise ValueError(f"Duplicate bar for symbol={sym} at timestamp={ts}.")
            bucket[sym] = bar

        self._universe_by_ts: dict[datetime, frozenset[str]] | None = None
        if universe_df is not None:
            if not {"timestamp", "symbol"}.issubset(universe_df.columns):
                raise ValueError("universe_df must contain 'timestamp' and 'symbol' columns.")
            uni_norm = _normalize_timestamp_col(universe_df, "timestamp")
            grouped_uni: dict[datetime, set[str]] = defaultdict(set)
            for ts_val, sym_val in uni_norm.select(["timestamp", "symbol"]).iter_rows():
                grouped_uni[_to_utc(ts_val)].add(str(sym_val))
            self._universe_by_ts = {ts: frozenset(syms) for ts, syms in grouped_uni.items()}

        self._actions_by_ts: dict[datetime, list[CorporateAction]] = defaultdict(list)
        if corporate_actions_df is not None:
            req_ca = {"symbol", "ex_date", "action_type", "value"}
            if not req_ca.issubset(corporate_actions_df.columns):
                raise ValueError(f"corporate_actions_df must contain columns: {sorted(req_ca)}")
            ca_norm = _normalize_timestamp_col(corporate_actions_df, "ex_date")
            for row in ca_norm.select(["symbol", "ex_date", "action_type", "value"]).iter_rows(
                named=True
            ):
                ex_dt = _to_utc(row["ex_date"])
                ca = CorporateAction(
                    symbol=str(row["symbol"]),
                    ex_date=ex_dt,
                    action_type=CorporateActionType(str(row["action_type"]).upper()),
                    value=float(row["value"]),
                )
                self._actions_by_ts[ex_dt].append(ca)

        all_timestamps = set(self._bars_by_ts.keys()) | set(self._actions_by_ts.keys())
        self._timestamps: list[datetime] = sorted(all_timestamps)
        self._view = PointInTimeDataView()

    @classmethod
    def from_parquet(
        cls,
        bars_path: str | Path,
        universe_path: str | Path | None = None,
        corporate_actions_path: str | Path | None = None,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        symbols: Sequence[str] | None = None,
    ) -> ParquetDataFeed:
        """Load filtered Parquet datasets efficiently via DuckDB into Polars."""
        con = duckdb.connect()
        try:
            bars_sql = f"SELECT * FROM read_parquet('{Path(bars_path).as_posix()}')"
            clauses: list[str] = []
            params: list[object] = []

            if start_date is not None:
                clauses.append("timestamp >= ?")
                params.append(_to_utc(start_date))
            if end_date is not None:
                clauses.append("timestamp <= ?")
                params.append(_to_utc(end_date))
            if symbols:
                placeholders = ", ".join(["?"] * len(symbols))
                clauses.append(f"symbol IN ({placeholders})")
                params.extend(symbols)

            if clauses:
                bars_sql += " WHERE " + " AND ".join(clauses)

            bars_df = _duckdb_to_polars(con.execute(bars_sql, params))

            universe_df: pl.DataFrame | None = None
            if universe_path is not None:
                uni_sql = f"SELECT * FROM read_parquet('{Path(universe_path).as_posix()}')"
                u_clauses: list[str] = []
                u_params: list[object] = []
                if start_date is not None:
                    u_clauses.append("timestamp >= ?")
                    u_params.append(_to_utc(start_date))
                if end_date is not None:
                    u_clauses.append("timestamp <= ?")
                    u_params.append(_to_utc(end_date))
                if u_clauses:
                    uni_sql += " WHERE " + " AND ".join(u_clauses)
                universe_df = _duckdb_to_polars(con.execute(uni_sql, u_params))

            actions_df: pl.DataFrame | None = None
            if corporate_actions_path is not None:
                ca_sql = f"SELECT * FROM read_parquet('{Path(corporate_actions_path).as_posix()}')"
                ca_clauses: list[str] = []
                ca_params: list[object] = []
                if start_date is not None:
                    ca_clauses.append("ex_date >= ?")
                    ca_params.append(_to_utc(start_date))
                if end_date is not None:
                    ca_clauses.append("ex_date <= ?")
                    ca_params.append(_to_utc(end_date))
                if ca_clauses:
                    ca_sql += " WHERE " + " AND ".join(ca_clauses)
                actions_df = _duckdb_to_polars(con.execute(ca_sql, ca_params))
        finally:
            con.close()

        return cls(
            bars_df=bars_df,
            universe_df=universe_df,
            corporate_actions_df=actions_df,
        )

    @property
    def view(self) -> PointInTimeDataView:
        return self._view

    def __iter__(self) -> Iterator[MarketEvent]:
        self._view = PointInTimeDataView()
        for ts in self._timestamps:
            bars = self._bars_by_ts.get(ts, {})
            if self._universe_by_ts is not None:
                active = self._universe_by_ts.get(ts, frozenset())
            else:
                active = frozenset(bars.keys())

            actions = tuple(self._actions_by_ts.get(ts, ()))
            self._view._advance(ts, bars, active, actions)

            yield MarketEvent(
                timestamp=ts,
                bars=MappingProxyType(bars),
                active_universe=active,
                corporate_actions=actions,
            )