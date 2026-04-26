"""
validation/anomaly.py
Detects bad ticks, stale data, volume spikes, and price anomalies.
Every ingested record passes through here before touching the warehouse.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List

from config.settings import CONFIG

logger = logging.getLogger(__name__)


@dataclass
class AnomalyIssue:
    """Describes a single detected anomaly."""
    field: str              # Which field triggered the issue
    code: str               # Machine-readable code e.g. "PRICE_SPIKE"
    message: str
    severity: str           # "warning" | "critical"
    value: float = 0.0      # The offending value


class AnomalyDetector:
    """
    Stateful anomaly detector. Maintains rolling statistics per instrument
    to compute z-scores and detect relative anomalies.
    """

    def __init__(self):
        self._price_history: dict = {}   # instrument → recent prices
        self._vol_history: dict = {}     # instrument → recent volumes
        self._last_tick_time: dict = {}  # instrument → last timestamp

    def check_tick(self, tick) -> List[AnomalyIssue]:
        """Runs all anomaly checks on a live tick. Returns list of issues."""
        issues: List[AnomalyIssue] = []
        issues += self._check_price_spike(tick)
        issues += self._check_crossed_quotes(tick)
        issues += self._check_stale(tick)
        issues += self._check_volume_spike(tick)
        self._update_state(tick)
        return issues

    def check_ohlcv(self, candle) -> List[AnomalyIssue]:
        """Runs anomaly checks on an OHLCV candle."""
        issues: List[AnomalyIssue] = []
        if not candle.is_valid():
            issues.append(AnomalyIssue(
                field="ohlcv",
                code="INVALID_CANDLE",
                message=f"OHLCV integrity violated: L={candle.low} O={candle.open} H={candle.high} C={candle.close}",
                severity="critical",
            ))
        issues += self._check_candle_price_spike(candle)
        return issues

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_price_spike(self, tick) -> List[AnomalyIssue]:
        history = self._price_history.get(tick.instrument, [])
        if not history:
            return []

        last_price = history[-1]
        pct_change = abs(tick.ltp - last_price) / last_price * 100
        threshold = CONFIG.validation.max_price_change_pct

        if pct_change > threshold:
            severity = "critical" if pct_change > threshold * 2 else "warning"
            return [AnomalyIssue(
                field="ltp",
                code="PRICE_SPIKE",
                message=f"{tick.instrument} price moved {pct_change:.1f}% in one tick "
                        f"({last_price:.2f} → {tick.ltp:.2f})",
                severity=severity,
                value=pct_change,
            )]
        return []

    def _check_crossed_quotes(self, tick) -> List[AnomalyIssue]:
        if tick.bid > tick.ask:
            return [AnomalyIssue(
                field="bid/ask",
                code="CROSSED_QUOTE",
                message=f"Bid {tick.bid} > Ask {tick.ask} for {tick.instrument}",
                severity="critical",
                value=tick.bid - tick.ask,
            )]
        return []

    def _check_stale(self, tick) -> List[AnomalyIssue]:
        last = self._last_tick_time.get(tick.instrument)
        if last is None:
            return []

        gap_seconds = (tick.timestamp - last).total_seconds()
        threshold = CONFIG.validation.stale_data_seconds

        if gap_seconds > threshold and self._is_market_hours(tick.timestamp):
            return [AnomalyIssue(
                field="timestamp",
                code="STALE_DATA",
                message=f"{tick.instrument}: no tick for {gap_seconds:.0f}s during market hours",
                severity="warning",
                value=gap_seconds,
            )]
        return []

    def _check_volume_spike(self, tick) -> List[AnomalyIssue]:
        history = self._vol_history.get(tick.instrument, [])
        if len(history) < 5:
            return []

        mean = sum(history) / len(history)
        std = (sum((v - mean) ** 2 for v in history) / len(history)) ** 0.5
        if std == 0:
            return []

        z = (tick.volume - mean) / std
        threshold = CONFIG.validation.max_volume_z_score

        if z > threshold:
            return [AnomalyIssue(
                field="volume",
                code="VOLUME_SPIKE",
                message=f"{tick.instrument} volume z-score={z:.1f} (threshold={threshold})",
                severity="warning",
                value=z,
            )]
        return []

    def _check_candle_price_spike(self, candle) -> List[AnomalyIssue]:
        """Flag candles where high/low range exceeds normal circuit limits."""
        range_pct = (candle.high - candle.low) / candle.low * 100 if candle.low > 0 else 0
        if range_pct > CONFIG.validation.max_price_change_pct:
            return [AnomalyIssue(
                field="high/low",
                code="CANDLE_RANGE_SPIKE",
                message=f"{candle.instrument} candle range {range_pct:.1f}% exceeds threshold",
                severity="warning",
                value=range_pct,
            )]
        return []

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _update_state(self, tick):
        hist = self._price_history.setdefault(tick.instrument, [])
        hist.append(tick.ltp)
        if len(hist) > 100:
            hist.pop(0)

        vol_hist = self._vol_history.setdefault(tick.instrument, [])
        vol_hist.append(tick.volume)
        if len(vol_hist) > 100:
            vol_hist.pop(0)

        self._last_tick_time[tick.instrument] = tick.timestamp

    def _is_market_hours(self, ts: datetime) -> bool:
        """Returns True if timestamp is within NSE market hours (IST 09:15–15:30)."""
        # Simplified: check hour in UTC (09:15 IST = 03:45 UTC)
        hour, minute = ts.hour, ts.minute
        total_minutes = hour * 60 + minute
        # NSE: 03:45 UTC to 10:00 UTC
        return 225 <= total_minutes <= 600
