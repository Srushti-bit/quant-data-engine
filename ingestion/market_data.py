"""
ingestion/market_data.py
Real-time and batch ingestion for market data: OHLCV, tick data, depth.
Supports both streaming (Kafka) and batch (REST/CSV) modes.
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, date
from enum import Enum
from typing import Iterator, List, Optional

logger = logging.getLogger(__name__)


class DataMode(str, Enum):
    STREAMING = "streaming"
    BATCH = "batch"


@dataclass
class Tick:
    """Atomic market event — one price update from the exchange."""
    instrument: str
    timestamp: datetime
    ltp: float             # Last traded price
    volume: int
    bid: float
    ask: float
    oi: Optional[int] = None       # Open interest (for derivatives)
    source: str = "NSE"

    def is_valid(self) -> bool:
        return (
            self.ltp > 0
            and self.bid > 0
            and self.ask > 0
            and self.bid <= self.ask          # No crossed quotes
            and self.volume >= 0
        )


@dataclass
class OHLCV:
    """Aggregated OHLCV candle for a given timeframe."""
    instrument: str
    timeframe: str          # "1min", "5min", "1day", etc.
    timestamp: datetime     # Candle open time
    open: float
    high: float
    low: float
    close: float
    volume: int
    oi: Optional[int] = None

    def is_valid(self) -> bool:
        return (
            self.low <= self.open <= self.high
            and self.low <= self.close <= self.high
            and self.low <= self.high
            and self.volume >= 0
        )


class MarketDataIngester:
    """
    Fetches and normalizes market data from exchange feeds.
    Supports both streaming (via Kafka producer) and batch (REST API) modes.
    """

    SUPPORTED_TIMEFRAMES = ["1min", "3min", "5min", "15min", "30min", "1hour", "1day"]

    def __init__(self, mode: DataMode = DataMode.STREAMING):
        self.mode = mode
        self._tick_buffer: List[Tick] = []
        self._ingested_count = 0

    # ------------------------------------------------------------------
    # Streaming mode
    # ------------------------------------------------------------------

    def stream_ticks(self, instrument: str) -> Iterator[Tick]:
        """
        Yields live Tick objects from the exchange websocket feed.
        Runs indefinitely; reconnects on failure with exponential backoff.
        """
        backoff = 1
        while True:
            try:
                logger.info(f"[STREAM] Connecting to tick feed: {instrument}")
                for raw in self._connect_websocket(instrument):
                    tick = self._parse_tick(raw, instrument)
                    if tick and tick.is_valid():
                        self._ingested_count += 1
                        backoff = 1        # Reset on success
                        yield tick
                    else:
                        logger.warning(f"[STREAM] Dropped invalid tick: {raw}")
            except ConnectionError as e:
                logger.error(f"[STREAM] Disconnected: {e}. Retrying in {backoff}s")
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)

    def _connect_websocket(self, instrument: str):
        """
        Stub: replace with actual NSE/broker WebSocket client.
        In production: connect to NSE DotEx or broker WS feed.
        """
        raise NotImplementedError("Wire up real WebSocket client here")

    # ------------------------------------------------------------------
    # Batch mode
    # ------------------------------------------------------------------

    def fetch_ohlcv(
        self,
        instrument: str,
        timeframe: str,
        start: date,
        end: date,
    ) -> List[OHLCV]:
        """
        Fetches historical OHLCV data from REST API for the given range.
        Validates each candle before returning.
        """
        if timeframe not in self.SUPPORTED_TIMEFRAMES:
            raise ValueError(f"Unsupported timeframe: {timeframe}. Use one of {self.SUPPORTED_TIMEFRAMES}")

        logger.info(f"[BATCH] Fetching {instrument} {timeframe} from {start} to {end}")
        raw_candles = self._fetch_from_api(instrument, timeframe, start, end)

        candles = []
        for raw in raw_candles:
            candle = self._parse_ohlcv(raw, instrument, timeframe)
            if candle.is_valid():
                candles.append(candle)
            else:
                logger.warning(f"[BATCH] Invalid candle dropped: {raw}")

        logger.info(f"[BATCH] Loaded {len(candles)} candles for {instrument}/{timeframe}")
        return candles

    def _fetch_from_api(self, instrument, timeframe, start, end) -> List[dict]:
        """Stub: replace with actual NSE historical data API call."""
        raise NotImplementedError("Wire up REST API client here")

    # ------------------------------------------------------------------
    # Parsers
    # ------------------------------------------------------------------

    def _parse_tick(self, raw: dict, instrument: str) -> Optional[Tick]:
        try:
            return Tick(
                instrument=instrument,
                timestamp=datetime.fromisoformat(raw["timestamp"]),
                ltp=float(raw["ltp"]),
                volume=int(raw["volume"]),
                bid=float(raw["bid"]),
                ask=float(raw["ask"]),
                oi=raw.get("oi"),
                source=raw.get("source", "NSE"),
            )
        except (KeyError, ValueError) as e:
            logger.error(f"Tick parse error: {e} | raw={raw}")
            return None

    def _parse_ohlcv(self, raw: dict, instrument: str, timeframe: str) -> OHLCV:
        return OHLCV(
            instrument=instrument,
            timeframe=timeframe,
            timestamp=datetime.fromisoformat(raw["timestamp"]),
            open=float(raw["open"]),
            high=float(raw["high"]),
            low=float(raw["low"]),
            close=float(raw["close"]),
            volume=int(raw["volume"]),
            oi=raw.get("oi"),
        )

    @property
    def ingested_count(self) -> int:
        return self._ingested_count
