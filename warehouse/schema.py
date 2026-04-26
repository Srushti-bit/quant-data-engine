"""
warehouse/schema.py
Defines the partitioning schema for the time-series warehouse.
Partition key: instrument / timeframe / datatype
Optimised for fast backtest range reads and append-only writes.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal


DataType = Literal["tick", "ohlcv", "options_chain", "greeks", "iv_surface", "signals", "features"]


@dataclass
class PartitionKey:
    """
    Uniquely identifies a storage partition.
    Maps to a directory path: <base>/<instrument>/<timeframe>/<datatype>/
    
    Example: data/warehouse/NIFTY/1min/ohlcv/
    """
    instrument: str
    timeframe: str      # "tick" for tick data, "1min"/"1day" etc for OHLCV
    datatype: DataType

    def to_path(self, base: Path) -> Path:
        return base / self.instrument / self.timeframe / self.datatype

    def __str__(self):
        return f"{self.instrument}/{self.timeframe}/{self.datatype}"


# ------------------------------------------------------------------
# Column schemas (Parquet column names per datatype)
# ------------------------------------------------------------------

TICK_SCHEMA = {
    "timestamp": "int64",    # Unix nanoseconds — avoids tz overhead
    "ltp": "float64",
    "volume": "int64",
    "bid": "float64",
    "ask": "float64",
    "oi": "int64",
    "source": "string",
}

OHLCV_SCHEMA = {
    "timestamp": "int64",
    "open": "float64",
    "high": "float64",
    "low": "float64",
    "close": "float64",
    "volume": "int64",
    "oi": "int64",
}

OPTIONS_SCHEMA = {
    "timestamp": "int64",
    "expiry": "int64",
    "strike": "float64",
    "option_type": "string",   # "CE" | "PE"
    "ltp": "float64",
    "iv": "float64",
    "delta": "float64",
    "gamma": "float64",
    "vega": "float64",
    "theta": "float64",
    "rho": "float64",
    "oi": "int64",
    "volume": "int64",
}

IV_SURFACE_SCHEMA = {
    "timestamp": "int64",
    "expiry": "int64",
    "strike": "float64",
    "moneyness": "float64",    # strike / spot
    "iv": "float64",
    "term_days": "int64",
}

SCHEMA_MAP: dict[str, dict] = {
    "tick": TICK_SCHEMA,
    "ohlcv": OHLCV_SCHEMA,
    "options_chain": OPTIONS_SCHEMA,
    "iv_surface": IV_SURFACE_SCHEMA,
}
