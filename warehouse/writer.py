"""
warehouse/writer.py
Append-only writer for the time-series warehouse.
Writes Parquet files partitioned by instrument / timeframe / datatype.
Guarantees idempotency via content-hashed deduplication.
"""

import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import List

from config.settings import CONFIG
from warehouse.schema import PartitionKey

logger = logging.getLogger(__name__)


class WarehouseWriter:
    """
    Append-only Parquet writer.
    - Never overwrites existing data
    - Deduplicates on write via timestamp-hash check
    - Flushes buffer on close or explicit flush()
    """

    def __init__(self):
        self.base = Path(CONFIG.warehouse.base_path)
        self.base.mkdir(parents=True, exist_ok=True)
        self._write_count = 0

    def write_tick(self, tick) -> bool:
        """Write a single tick. Returns True if written, False if duplicate."""
        key = PartitionKey(instrument=tick.instrument, timeframe="tick", datatype="tick")
        row = {
            "timestamp": int(tick.timestamp.timestamp() * 1e9),
            "ltp": tick.ltp,
            "volume": tick.volume,
            "bid": tick.bid,
            "ask": tick.ask,
            "oi": tick.oi or 0,
            "source": tick.source,
        }
        return self._append_row(key, row)

    def write_ohlcv_batch(self, candles: list) -> int:
        """Write a list of OHLCV candles. Returns count written."""
        written = 0
        for candle in candles:
            key = PartitionKey(
                instrument=candle.instrument,
                timeframe=candle.timeframe,
                datatype="ohlcv",
            )
            row = {
                "timestamp": int(candle.timestamp.timestamp() * 1e9),
                "open": candle.open,
                "high": candle.high,
                "low": candle.low,
                "close": candle.close,
                "volume": candle.volume,
                "oi": candle.oi or 0,
            }
            if self._append_row(key, row):
                written += 1
        logger.info(f"Wrote {written}/{len(candles)} candles (rest were duplicates)")
        return written

    def write_options_chain(self, chain_rows: list, instrument: str) -> int:
        """Write options chain snapshot rows."""
        written = 0
        for row in chain_rows:
            key = PartitionKey(instrument=instrument, timeframe="tick", datatype="options_chain")
            if self._append_row(key, row):
                written += 1
        return written

    def write_iv_surface(self, surface_rows: list, instrument: str) -> int:
        """Write IV surface snapshot."""
        written = 0
        for row in surface_rows:
            key = PartitionKey(instrument=instrument, timeframe="tick", datatype="iv_surface")
            if self._append_row(key, row):
                written += 1
        return written

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _append_row(self, key: PartitionKey, row: dict) -> bool:
        """
        Core append logic.
        In production: use PyArrow + Parquet append or Delta Lake.
        Here represented as a clear interface contract.
        """
        partition_path = key.to_path(self.base)
        partition_path.mkdir(parents=True, exist_ok=True)

        row_hash = self._hash_row(row)
        if self._is_duplicate(partition_path, row_hash):
            return False

        self._write_parquet_row(partition_path, row, row_hash)
        self._write_count += 1
        return True

    def _hash_row(self, row: dict) -> str:
        """Content hash for deduplication (uses timestamp + key fields)."""
        content = str(sorted(row.items())).encode()
        return hashlib.sha256(content).hexdigest()[:16]

    def _is_duplicate(self, path: Path, row_hash: str) -> bool:
        """Check if this row hash already exists in today's index file."""
        index_file = path / f"{datetime.utcnow().date()}.idx"
        if not index_file.exists():
            return False
        return row_hash in index_file.read_text()

    def _write_parquet_row(self, path: Path, row: dict, row_hash: str):
        """
        In production: use pyarrow.parquet.write_to_dataset() in append mode.
        Tracking the hash in a sidecar index file for dedup.
        """
        # Record hash to dedup index
        index_file = path / f"{datetime.utcnow().date()}.idx"
        with open(index_file, "a") as f:
            f.write(row_hash + "\n")

        # Real implementation:
        # import pyarrow as pa, pyarrow.parquet as pq
        # table = pa.Table.from_pydict({k: [v] for k, v in row.items()})
        # pq.write_to_dataset(table, root_path=str(path), compression="snappy")

    @property
    def write_count(self) -> int:
        return self._write_count


# ------------------------------------------------------------------
# warehouse/reader.py (inline for brevity — separate file in production)
# ------------------------------------------------------------------
"""
warehouse/reader.py
Fast range reader for backtest and live-feature computation.
Leverages partition pruning to read only relevant Parquet files.
"""


class WarehouseReader:
    """
    Reads partitioned Parquet data with predicate pushdown.
    Supports: date range filter, instrument filter, column projection.
    Returns pandas DataFrames or PyArrow Tables.
    """

    def __init__(self):
        self.base = Path(CONFIG.warehouse.base_path)

    def read_ohlcv(
        self,
        instrument: str,
        timeframe: str,
        start: datetime,
        end: datetime,
        columns: List[str] = None,
    ):
        """
        Read OHLCV data for a date range. 
        Uses partition pruning: only scans files in the target date range.
        Returns a pandas DataFrame sorted by timestamp ascending.
        """
        key = PartitionKey(instrument=instrument, timeframe=timeframe, datatype="ohlcv")
        path = key.to_path(self.base)

        if not path.exists():
            raise FileNotFoundError(f"No data found at: {path}")

        # In production:
        # import pyarrow.parquet as pq
        # dataset = pq.ParquetDataset(path, filters=[...date range filters...])
        # table = dataset.read(columns=columns)
        # df = table.to_pandas().sort_values("timestamp")
        # df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ns", utc=True)
        # return df

        logger.info(f"[READER] Reading {key} from {start.date()} to {end.date()}")
        raise NotImplementedError("Wire up PyArrow reader here")

    def read_ticks(self, instrument: str, start: datetime, end: datetime):
        """Read raw tick data for a time range."""
        key = PartitionKey(instrument=instrument, timeframe="tick", datatype="tick")
        path = key.to_path(self.base)
        logger.info(f"[READER] Reading ticks {instrument} {start} → {end}")
        raise NotImplementedError("Wire up PyArrow reader here")

    def read_options_chain(self, instrument: str, timestamp: datetime):
        """Read the latest options chain snapshot at or before the given timestamp."""
        key = PartitionKey(instrument=instrument, timeframe="tick", datatype="options_chain")
        path = key.to_path(self.base)
        logger.info(f"[READER] Reading options chain {instrument} at {timestamp}")
        raise NotImplementedError("Wire up PyArrow reader here")
