"""
ingestion/pipeline.py
Orchestrates both batch and streaming ingestion pipelines.
Coordinates ingestion → validation → warehouse write for all data types.
"""

import logging
import signal
import sys
from datetime import date, timedelta
from typing import List

from config.settings import CONFIG
from ingestion.market_data import MarketDataIngester, DataMode, Tick, OHLCV
from validation.normalizer import DataNormalizer
from validation.anomaly import AnomalyDetector
from warehouse.writer import WarehouseWriter
from monitoring.health import HealthMonitor
from monitoring.latency import LatencyTracker

logger = logging.getLogger(__name__)


class DataPipeline:
    """
    Master pipeline that wires together:
      Ingestion → Validation → Normalization → Warehouse Write → Health Check
    
    Supports two modes:
      - STREAMING: continuous real-time tick processing via Kafka
      - BATCH: end-of-day historical backfill via REST API
    """

    INSTRUMENTS = [
        "NIFTY", "BANKNIFTY", "FINNIFTY",
        "RELIANCE", "TCS", "INFY", "HDFCBANK", "ICICIBANK",
    ]
    TIMEFRAMES = ["1min", "5min", "15min", "1hour", "1day"]

    def __init__(self):
        self.ingester = MarketDataIngester()
        self.normalizer = DataNormalizer()
        self.anomaly_detector = AnomalyDetector()
        self.writer = WarehouseWriter()
        self.health = HealthMonitor()
        self.latency = LatencyTracker()
        self._running = False

    # ------------------------------------------------------------------
    # Streaming pipeline
    # ------------------------------------------------------------------

    def run_streaming(self, instruments: List[str] = None):
        """
        Starts real-time ingestion for each instrument in a thread pool.
        Gracefully shuts down on SIGTERM/SIGINT.
        """
        instruments = instruments or self.INSTRUMENTS
        self._running = True

        # Handle graceful shutdown
        signal.signal(signal.SIGTERM, self._shutdown)
        signal.signal(signal.SIGINT, self._shutdown)

        logger.info(f"[PIPELINE] Starting streaming for {len(instruments)} instruments")

        # In production: use asyncio or threading to run all instruments concurrently.
        # Simplified single-instrument loop shown here for clarity.
        for instrument in instruments:
            self._stream_instrument(instrument)

    def _stream_instrument(self, instrument: str):
        """Processes live ticks for one instrument."""
        for tick in self.ingester.stream_ticks(instrument):
            if not self._running:
                break

            start_ns = self.latency.start()
            try:
                self._process_tick(tick)
            except Exception as e:
                logger.error(f"[PIPELINE] Error processing tick {instrument}: {e}")
            finally:
                elapsed_ms = self.latency.end(start_ns)
                self.health.record_tick(instrument, elapsed_ms)

    def _process_tick(self, tick: Tick):
        """Validate → normalize → write a single tick."""
        # 1. Anomaly check
        issues = self.anomaly_detector.check_tick(tick)
        if issues:
            logger.warning(f"Anomalies detected in {tick.instrument}: {issues}")
            if any(i.severity == "critical" for i in issues):
                return   # Drop critically bad ticks

        # 2. Normalize (corporate actions, unit conversions)
        normalized = self.normalizer.normalize_tick(tick)

        # 3. Write to warehouse
        self.writer.write_tick(normalized)

    # ------------------------------------------------------------------
    # Batch pipeline
    # ------------------------------------------------------------------

    def run_batch(
        self,
        start: date = None,
        end: date = None,
        instruments: List[str] = None,
        timeframes: List[str] = None,
    ):
        """
        Runs end-of-day batch ingestion for historical OHLCV.
        Idempotent: re-running never duplicates data.
        """
        end = end or date.today()
        start = start or end - timedelta(days=CONFIG.ingestion.batch_lookback_days)
        instruments = instruments or self.INSTRUMENTS
        timeframes = timeframes or self.TIMEFRAMES

        logger.info(f"[BATCH] Running for {start} → {end}, "
                    f"{len(instruments)} instruments, {len(timeframes)} timeframes")

        total_candles = 0
        for instrument in instruments:
            for tf in timeframes:
                candles = self._batch_ingest_ohlcv(instrument, tf, start, end)
                total_candles += len(candles)

        logger.info(f"[BATCH] Complete. {total_candles} candles written.")
        self.health.record_batch_run(success=True, candles=total_candles)

    def _batch_ingest_ohlcv(
        self, instrument: str, timeframe: str, start: date, end: date
    ) -> List[OHLCV]:
        """Fetch → validate → normalize → write OHLCV for one instrument/timeframe."""
        try:
            candles = self.ingester.fetch_ohlcv(instrument, timeframe, start, end)

            validated = []
            for candle in candles:
                issues = self.anomaly_detector.check_ohlcv(candle)
                if not any(i.severity == "critical" for i in issues):
                    normalized = self.normalizer.normalize_ohlcv(candle)
                    validated.append(normalized)

            self.writer.write_ohlcv_batch(validated)
            logger.info(f"[BATCH] {instrument}/{timeframe}: {len(validated)} candles")
            return validated

        except Exception as e:
            logger.error(f"[BATCH] Failed {instrument}/{timeframe}: {e}")
            self.health.record_batch_error(instrument, timeframe, str(e))
            return []

    def _shutdown(self, signum, frame):
        logger.info("[PIPELINE] Shutdown signal received. Draining...")
        self._running = False
        sys.exit(0)


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    parser = argparse.ArgumentParser(description="Quant Data Engine Pipeline")
    parser.add_argument("--mode", choices=["streaming", "batch"], default="batch")
    parser.add_argument("--start", help="Batch start date YYYY-MM-DD")
    parser.add_argument("--end", help="Batch end date YYYY-MM-DD")
    args = parser.parse_args()

    pipeline = DataPipeline()

    if args.mode == "streaming":
        pipeline.run_streaming()
    else:
        start = date.fromisoformat(args.start) if args.start else None
        end = date.fromisoformat(args.end) if args.end else None
        pipeline.run_batch(start=start, end=end)
