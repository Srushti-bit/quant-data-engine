"""
monitoring/health.py
Data freshness, completeness, and pipeline health monitoring.

monitoring/latency.py
Per-instrument ingestion latency tracking.

monitoring/alerts.py
Alert dispatcher: Slack, email, and logging.
(All inlined for single-file reference; split in production.)
"""

import logging
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

from config.settings import CONFIG

logger = logging.getLogger(__name__)


# ======================================================================
# HealthMonitor — data freshness & completeness
# ======================================================================

@dataclass
class HealthStatus:
    """Snapshot of pipeline health at a point in time."""
    timestamp: datetime
    instrument: str
    last_tick_age_seconds: float    # How old is the latest tick?
    ticks_per_minute: float
    latency_p95_ms: float
    is_healthy: bool
    issues: List[str] = field(default_factory=list)


class HealthMonitor:
    """
    Tracks data freshness and completeness per instrument.
    Emits alerts when health degrades below configured thresholds.
    """

    def __init__(self):
        self._last_tick_time: Dict[str, datetime] = {}
        self._tick_rate: Dict[str, deque] = defaultdict(lambda: deque(maxlen=60))
        self._batch_errors: List[dict] = []
        self._alert_dispatcher = AlertDispatcher()

    def record_tick(self, instrument: str, latency_ms: float):
        """Called after every successfully processed tick."""
        now = datetime.utcnow()
        self._last_tick_time[instrument] = now
        self._tick_rate[instrument].append(now)

        # Alert on high latency
        if latency_ms > CONFIG.monitoring.latency_crit_ms:
            self._alert_dispatcher.send(
                level="critical",
                message=f"Ingestion latency CRITICAL: {instrument} {latency_ms:.0f}ms",
                context={"instrument": instrument, "latency_ms": latency_ms},
            )
        elif latency_ms > CONFIG.monitoring.latency_warn_ms:
            self._alert_dispatcher.send(
                level="warning",
                message=f"Ingestion latency WARNING: {instrument} {latency_ms:.0f}ms",
                context={"instrument": instrument, "latency_ms": latency_ms},
            )

    def record_batch_run(self, success: bool, candles: int):
        logger.info(f"Batch run complete: success={success}, candles={candles}")

    def record_batch_error(self, instrument: str, timeframe: str, error: str):
        entry = {"instrument": instrument, "timeframe": timeframe, "error": error,
                 "timestamp": datetime.utcnow().isoformat()}
        self._batch_errors.append(entry)
        self._alert_dispatcher.send(
            level="error",
            message=f"Batch ingestion error: {instrument}/{timeframe}",
            context=entry,
        )

    def check_freshness(self, instrument: str) -> HealthStatus:
        """
        Returns current health status for an instrument.
        Called by external health-check endpoints.
        """
        now = datetime.utcnow()
        last_tick = self._last_tick_time.get(instrument)
        issues = []

        if last_tick is None:
            age_seconds = float("inf")
            issues.append("No ticks received yet")
        else:
            age_seconds = (now - last_tick).total_seconds()

        # Freshness check
        if age_seconds > CONFIG.monitoring.freshness_warn_seconds:
            issues.append(f"Data stale: last tick {age_seconds:.0f}s ago")

        # Tick rate (ticks in last 60 seconds)
        recent = self._tick_rate.get(instrument, deque())
        recent_count = sum(1 for t in recent if (now - t).total_seconds() < 60)
        ticks_per_minute = recent_count

        is_healthy = len(issues) == 0

        if not is_healthy:
            self._alert_dispatcher.send(
                level="warning",
                message=f"Health check failed: {instrument}",
                context={"issues": issues},
            )

        return HealthStatus(
            timestamp=now,
            instrument=instrument,
            last_tick_age_seconds=age_seconds,
            ticks_per_minute=ticks_per_minute,
            latency_p95_ms=0.0,   # Populated by LatencyTracker in production
            is_healthy=is_healthy,
            issues=issues,
        )

    def run_all_checks(self, instruments: List[str]) -> Dict[str, HealthStatus]:
        """Runs freshness checks for all instruments. Returns dict keyed by instrument."""
        return {inst: self.check_freshness(inst) for inst in instruments}


# ======================================================================
# LatencyTracker
# ======================================================================

class LatencyTracker:
    """
    Tracks per-path ingestion latency with percentile computation.
    Stores a rolling 1000-sample window per instrument.
    """

    def __init__(self):
        self._samples: Dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))

    def start(self) -> int:
        """Returns current time in nanoseconds for high-precision timing."""
        return time.perf_counter_ns()

    def end(self, start_ns: int, instrument: str = "default") -> float:
        """Records elapsed time and returns milliseconds elapsed."""
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6
        self._samples[instrument].append(elapsed_ms)
        return elapsed_ms

    def percentile(self, instrument: str, pct: float) -> Optional[float]:
        """Returns the Nth percentile latency for an instrument (e.g. p95)."""
        samples = sorted(self._samples.get(instrument, []))
        if not samples:
            return None
        idx = int(len(samples) * pct / 100)
        return samples[min(idx, len(samples) - 1)]

    def summary(self, instrument: str) -> dict:
        samples = sorted(self._samples.get(instrument, []))
        if not samples:
            return {}
        n = len(samples)
        return {
            "count": n,
            "min_ms": round(samples[0], 2),
            "median_ms": round(samples[n // 2], 2),
            "p95_ms": round(samples[int(n * 0.95)], 2),
            "p99_ms": round(samples[int(n * 0.99)], 2),
            "max_ms": round(samples[-1], 2),
        }


# ======================================================================
# AlertDispatcher
# ======================================================================

class AlertDispatcher:
    """
    Routes alerts to configured channels: Slack, email, and logs.
    Implements deduplication: the same alert won't fire more than once per 5 minutes.
    """

    DEDUP_WINDOW_SECONDS = 300   # 5 minutes

    def __init__(self):
        self._recent_alerts: Dict[str, datetime] = {}

    def send(self, level: str, message: str, context: dict = None):
        """
        Dispatches an alert to all configured channels.
        Levels: "info" | "warning" | "error" | "critical"
        """
        # Deduplication: same message within window → skip
        now = datetime.utcnow()
        last_sent = self._recent_alerts.get(message)
        if last_sent and (now - last_sent).total_seconds() < self.DEDUP_WINDOW_SECONDS:
            return

        self._recent_alerts[message] = now

        # Always log
        log_fn = {
            "info": logger.info,
            "warning": logger.warning,
            "error": logger.error,
            "critical": logger.critical,
        }.get(level, logger.info)
        log_fn(f"[ALERT:{level.upper()}] {message} | context={context}")

        # Slack
        if "slack" in CONFIG.monitoring.alert_channels:
            self._send_slack(level, message, context)

        # Email
        if "email" in CONFIG.monitoring.alert_channels:
            self._send_email(level, message, context)

    def _send_slack(self, level: str, message: str, context: dict):
        """Posts to Slack via webhook. Stub: replace with requests.post call."""
        if not CONFIG.monitoring.slack_webhook:
            return

        emoji = {"info": "ℹ️", "warning": "⚠️", "error": "🔴", "critical": "🚨"}.get(level, "📢")
        payload = {
            "text": f"{emoji} *[{level.upper()}]* {message}",
            "attachments": [{"text": str(context), "color": "#ff0000" if level == "critical" else "#ffaa00"}],
        }
        # In production:
        # import requests
        # requests.post(CONFIG.monitoring.slack_webhook, json=payload, timeout=5)
        logger.debug(f"[SLACK] Would send: {payload['text']}")

    def _send_email(self, level: str, message: str, context: dict):
        """Sends email alert. Stub: replace with SMTP or SES client."""
        if not CONFIG.monitoring.alert_email:
            return
        # In production: use smtplib or boto3 SES
        logger.debug(f"[EMAIL] Would send to {CONFIG.monitoring.alert_email}: [{level}] {message}")
