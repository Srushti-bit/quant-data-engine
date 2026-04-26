"""
api/prices.py
Versioned get_price() API — primary data access interface for price data.
Consumed by strategy and ML teams. Never exposes raw warehouse internals.
"""

import logging
from dataclasses import dataclass
from datetime import datetime, date
from typing import Optional

logger = logging.getLogger(__name__)

# Version tag — bump when contract changes
API_VERSION = "v1"


@dataclass
class PriceData:
    """
    Typed return object for get_price().
    Provides both raw columns and convenience accessors.
    """
    instrument: str
    timeframe: str
    start: datetime
    end: datetime
    data: object           # pandas DataFrame: [timestamp, open, high, low, close, volume, oi]
    source_version: str = API_VERSION

    @property
    def closes(self):
        return self.data["close"]

    @property
    def returns(self):
        return self.data["close"].pct_change().dropna()

    @property
    def is_empty(self) -> bool:
        return self.data is None or len(self.data) == 0


def get_price(
    instrument: str,
    timeframe: str,
    start: str,                     # "YYYY-MM-DD"
    end: str,
    columns: Optional[list] = None,  # Projection pushdown
    adjust: bool = True,             # Apply split/dividend adjustments
) -> PriceData:
    """
    Primary price data accessor. 
    
    Args:
        instrument: NSE ticker symbol (e.g. "NIFTY", "RELIANCE")
        timeframe:  "1min" | "5min" | "15min" | "1hour" | "1day"
        start:      Inclusive start date "YYYY-MM-DD"
        end:        Inclusive end date "YYYY-MM-DD"
        columns:    Optional column projection. Default: all columns.
        adjust:     If True, applies corporate action adjustments.

    Returns:
        PriceData with .data as a pandas DataFrame

    Raises:
        ValueError:      Invalid instrument or timeframe
        DataNotFoundError: No data exists for the given range
    """
    _validate_price_params(instrument, timeframe, start, end)

    start_dt = datetime.fromisoformat(start)
    end_dt = datetime.fromisoformat(end)

    logger.info(f"[API:{API_VERSION}] get_price({instrument}, {timeframe}, {start}→{end})")

    from warehouse.writer import WarehouseReader
    reader = WarehouseReader()
    df = reader.read_ohlcv(instrument, timeframe, start_dt, end_dt, columns=columns)

    if adjust:
        df = _apply_adjustments(instrument, df)

    return PriceData(
        instrument=instrument,
        timeframe=timeframe,
        start=start_dt,
        end=end_dt,
        data=df,
    )


def _validate_price_params(instrument, timeframe, start, end):
    valid_timeframes = {"1min", "3min", "5min", "15min", "30min", "1hour", "1day"}
    if timeframe not in valid_timeframes:
        raise ValueError(f"Invalid timeframe '{timeframe}'. Valid: {valid_timeframes}")
    try:
        s, e = datetime.fromisoformat(start), datetime.fromisoformat(end)
        if s > e:
            raise ValueError(f"start ({start}) must be before end ({end})")
    except ValueError as err:
        raise ValueError(f"Invalid date format: {err}")


def _apply_adjustments(instrument: str, df) -> object:
    """
    Fetches corporate action history and back-adjusts prices.
    Handles: stock splits, bonuses, dividends.
    In production: fetch from corporate actions table in warehouse.
    """
    logger.debug(f"Applying corporate action adjustments for {instrument}")
    # Implementation: multiply historical prices by cumulative adjustment factor
    return df   # Placeholder: return as-is until adjustment table is wired
