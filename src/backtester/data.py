from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import duckdb
import numpy as np
import polars as pl

from backtester.events import (
    Bar,
    CorporateAction,
    CorporateActionType,
    MarketEvent,
)

_EMPTY_F64 = np.empty(0, dtype=np.float64)
_EMPTY_F64.flags.writeable = False

_VALID_FIELDS = frozenset({"open", "high", "low", "close", "volume"})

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
    if dt.tzinfo is UTC:
        return dt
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


class _SymbolBuffer:
    """Contiguous raw and incrementally point-in-time adjusted OHLCV buffers per symbol."""

    __slots__ = (
        "timestamps",
        "size",
        "capacity",
        "raw_open",
        "raw_high",
        "raw_low",
        "raw_close",
        "raw_volume",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "adj_volume",
    )

    def __init__(self, initial_capacity: int = 64) -> None:
        self.timestamps: list[datetime] = []
        self.size = 0
        self.capacity = initial_capacity
        self.raw_open = np.empty(initial_capacity, dtype=np.float64)
        self.raw_high = np.empty(initial_capacity, dtype=np.float64)
        self.raw_low = np.empty(initial_capacity, dtype=np.float64)
        self.raw_close = np.empty(initial_capacity, dtype=np.float64)
        self.raw_volume = np.empty(initial_capacity, dtype=np.float64)
        self.adj_open = np.empty(initial_capacity, dtype=np.float64)
        self.adj_high = np.empty(initial_capacity, dtype=np.float64)
        self.adj_low = np.empty(initial_capacity, dtype=np.float64)
        self.adj_close = np.empty(initial_capacity, dtype=np.float64)
        self.adj_volume = np.empty(initial_capacity, dtype=np.float64)

    def _grow(self) -> None:
        new_cap = self.capacity * 2
        n = self.size
        for attr in (
            "raw_open",
            "raw_high",
            "raw_low",
            "raw_close",
            "raw_volume",
            "adj_open",
            "adj_high",
            "adj_low",
            "adj_close",
            "adj_volume",
        ):
            old_arr = getattr(self, attr)
            new_arr = np.empty(new_cap, dtype=np.float64)
            new_arr[:n] = old_arr[:n]
            setattr(self, attr, new_arr)
        self.capacity = new_cap

    def append(self, bar: Bar) -> None:
        if self.size == self.capacity:
            self._grow()
        idx = self.size
        self.timestamps.append(bar.timestamp)
        self.raw_open[idx] = bar.open
        self.raw_high[idx] = bar.high
        self.raw_low[idx] = bar.low
        self.raw_close[idx] = bar.close
        self.raw_volume[idx] = bar.volume
        self.adj_open[idx] = bar.open
        self.adj_high[idx] = bar.high
        self.adj_low[idx] = bar.low
        self.adj_close[idx] = bar.close
        self.adj_volume[idx] = bar.volume
        self.size = idx + 1

    def apply_split(self, factor: float) -> None:
        n = self.size
        if n == 0:
            return
        inv = 1.0 / factor
        self.adj_open[:n] *= inv
        self.adj_high[:n] *= inv
        self.adj_low[:n] *= inv
        self.adj_close[:n] *= inv
        self.adj_volume[:n] *= factor

    def apply_price_factor(self, price_factor: float) -> None:
        n = self.size
        if n == 0:
            return
        self.adj_open[:n] *= price_factor
        self.adj_high[:n] *= price_factor
        self.adj_low[:n] *= price_factor
        self.adj_close[:n] *= price_factor

    def get_array(self, field: str, adjusted: bool) -> np.ndarray:
        prefix = "adj_" if adjusted else "raw_"
        return getattr(self, f"{prefix}{field}")


class PointInTimeDataView:
    """Append-only historical view that physically holds only bars with timestamp <= t."""

    def __init__(self) -> None:
        self._current_timestamp: datetime | None = None
        self._active_universe: frozenset[str] = frozenset()
        self._latest_bars: dict[str, Bar] = {}
        self._buffers: dict[str, _SymbolBuffer] = {}

    def _advance(
        self,
        timestamp: datetime,
        bars: dict[str, Bar],
        active_universe: frozenset[str],
        actions: tuple[CorporateAction, ...],
    ) -> None:
        self._current_timestamp = timestamp
        self._active_universe = active_universe

        # Adjust ONLY previously observed bars strictly when ex_date arrives (zero look-ahead).
        for action in actions:
            buf = self._buffers.get(action.symbol)
            if buf is None or buf.size == 0:
                continue
            if action.action_type is CorporateActionType.SPLIT:
                buf.apply_split(action.value)
            elif action.action_type is CorporateActionType.DIVIDEND:
                prev_bar = self._latest_bars.get(action.symbol)
                prev_close = prev_bar.close if prev_bar is not None else 0.0
                if prev_close > 0.0:
                    div_factor = max(0.0, 1.0 - (action.value / prev_close))
                    buf.apply_price_factor(div_factor)

        for sym, bar in bars.items():
            self._latest_bars[sym] = bar
            buf = self._buffers.get(sym)
            if buf is None:
                buf = _SymbolBuffer()
                self._buffers[sym] = buf
            buf.append(bar)

    @property
    def current_timestamp(self) -> datetime:
        if self._current_timestamp is None:
            raise RuntimeError("DataFeed has not started iterating yet.")
        return self._current_timestamp

    def active_universe(self) -> frozenset[str]:
        return self._active_universe

    def latest_bar(self, symbol: str) -> Bar | None:
        return self._latest_bars.get(symbol)

    def window(
        self,
        symbol: str,
        field: str,
        lookback: int,
        adjusted: bool = True,
    ) -> np.ndarray:
        """Return an immutable 1D float64 NumPy array of the last `lookback` values."""
        if lookback <= 0:
            raise ValueError("lookback must be a positive integer.")
        if field not in _VALID_FIELDS:
            raise ValueError(f"Unsupported field {field!r}; choose from {sorted(_VALID_FIELDS)}.")
        buf = self._buffers.get(symbol)
        if buf is None or buf.size == 0:
            return _EMPTY_F64

        end = buf.size
        start = max(0, end - lookback)
        arr = buf.get_array(field, adjusted)[start:end].copy()
        arr.flags.writeable = False
        return arr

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
        o_chunks: list[np.ndarray] = []
        h_chunks: list[np.ndarray] = []
        l_chunks: list[np.ndarray] = []
        c_chunks: list[np.ndarray] = []
        v_chunks: list[np.ndarray] = []

        for sym in symbols:
            buf = self._buffers.get(sym)
            if buf is None or buf.size == 0:
                continue
            end = buf.size
            start = max(0, end - lookback)
            length = end - start

            rows_sym.extend([sym] * length)
            rows_ts.extend(buf.timestamps[start:end])
            if adjusted:
                o_chunks.append(buf.adj_open[start:end])
                h_chunks.append(buf.adj_high[start:end])
                l_chunks.append(buf.adj_low[start:end])
                c_chunks.append(buf.adj_close[start:end])
                v_chunks.append(buf.adj_volume[start:end])
            else:
                o_chunks.append(buf.raw_open[start:end])
                h_chunks.append(buf.raw_high[start:end])
                l_chunks.append(buf.raw_low[start:end])
                c_chunks.append(buf.raw_close[start:end])
                v_chunks.append(buf.raw_volume[start:end])

        if not rows_sym:
            return pl.DataFrame(schema=HISTORY_SCHEMA)

        return pl.DataFrame(
            {
                "symbol": rows_sym,
                "timestamp": rows_ts,
                "open": np.concatenate(o_chunks),
                "high": np.concatenate(h_chunks),
                "low": np.concatenate(l_chunks),
                "close": np.concatenate(c_chunks),
                "volume": np.concatenate(v_chunks),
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
        last_raw_ts: datetime | None = None
        last_utc_ts: datetime | None = None
        last_bucket: dict[str, Bar] | None = None

        for sym, raw_ts, o, h, low, c, vol, tradable in bars_norm.iter_rows(named=False):
            if raw_ts == last_raw_ts and last_utc_ts is not None and last_bucket is not None:
                ts = last_utc_ts
                bucket = last_bucket
            else:
                ts = _to_utc(raw_ts)
                bucket = self._bars_by_ts.setdefault(ts, {})
                last_raw_ts = raw_ts
                last_utc_ts = ts
                last_bucket = bucket

            if sym in bucket:
                raise ValueError(f"Duplicate bar for symbol={sym} at timestamp={ts}.")
            bucket[sym] = Bar(
                symbol=sym,
                timestamp=ts,
                open=o,
                high=h,
                low=low,
                close=c,
                volume=vol,
                is_tradable=bool(tradable),
            )

        self._universe_by_ts: dict[datetime, frozenset[str]] | None = None
        if universe_df is not None:
            if not {"timestamp", "symbol"}.issubset(universe_df.columns):
                raise ValueError("universe_df must contain 'timestamp' and 'symbol' columns.")
            uni_norm = _normalize_timestamp_col(universe_df, "timestamp")
            grouped_uni: dict[datetime, set[str]] = defaultdict(set)
            for ts_val, sym_val in uni_norm.select(["timestamp", "symbol"]).iter_rows(named=False):
                grouped_uni[_to_utc(ts_val)].add(str(sym_val))
            self._universe_by_ts = {ts: frozenset(syms) for ts, syms in grouped_uni.items()}

        self._actions_by_ts: dict[datetime, list[CorporateAction]] = defaultdict(list)
        if corporate_actions_df is not None:
            req_ca = {"symbol", "ex_date", "action_type", "value"}
            if not req_ca.issubset(corporate_actions_df.columns):
                raise ValueError(f"corporate_actions_df must contain columns: {sorted(req_ca)}")
            ca_norm = _normalize_timestamp_col(corporate_actions_df, "ex_date")
            for sym_v, ex_v, act_v, val_v in ca_norm.select(
                ["symbol", "ex_date", "action_type", "value"]
            ).iter_rows(named=False):
                ex_dt = _to_utc(ex_v)
                ca = CorporateAction(
                    symbol=str(sym_v),
                    ex_date=ex_dt,
                    action_type=CorporateActionType(str(act_v).upper()),
                    value=float(val_v),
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