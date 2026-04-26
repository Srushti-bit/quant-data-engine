"""
config/settings.py
Centralized configuration for the Quant Data Engine.
All environment-specific values are read from env vars with safe defaults.
"""

import os
from dataclasses import dataclass, field
from typing import List


@dataclass
class WarehouseConfig:
    base_path: str = os.getenv("WAREHOUSE_PATH", "./data/warehouse")
    # Partition order: instrument / timeframe / datatype
    partition_keys: List[str] = field(default_factory=lambda: ["instrument", "timeframe", "datatype"])
    compression: str = "snappy"          # Best for append-only columnar writes
    row_group_size: int = 50_000         # Tuned for fast backtest range reads
    max_file_size_mb: int = 256


@dataclass
class IngestionConfig:
    # Streaming
    kafka_brokers: str = os.getenv("KAFKA_BROKERS", "localhost:9092")
    kafka_topics: List[str] = field(default_factory=lambda: [
        "market.tick", "market.ohlcv", "broker.orders", "alt.news"
    ])
    consumer_group: str = "data-engine-v1"

    # Batch
    batch_schedule_cron: str = "0 18 * * 1-5"   # Weekdays at 6 PM IST
    batch_lookback_days: int = 5                  # Re-fetch last 5 days for corrections

    # Source endpoints (override via env)
    nse_api_url: str = os.getenv("NSE_API_URL", "https://www.nseindia.com/api")
    broker_api_url: str = os.getenv("BROKER_API_URL", "http://localhost:8080")


@dataclass
class ValidationConfig:
    # Anomaly detection thresholds
    max_price_change_pct: float = 20.0       # Flag if price moves > 20% in one tick
    max_volume_z_score: float = 5.0          # Flag if volume > 5 std devs
    stale_data_seconds: int = 60             # Flag if no update for > 60s during market hours
    min_oi_match_pct: float = 95.0           # OI reconciliation tolerance


@dataclass
class MonitoringConfig:
    alert_channels: List[str] = field(default_factory=lambda: ["slack", "email"])
    slack_webhook: str = os.getenv("SLACK_WEBHOOK_URL", "")
    alert_email: str = os.getenv("ALERT_EMAIL", "")
    latency_warn_ms: int = 500               # Warn if ingestion latency > 500ms
    latency_crit_ms: int = 2000             # Critical if > 2s
    freshness_warn_seconds: int = 30


@dataclass
class AppConfig:
    warehouse: WarehouseConfig = field(default_factory=WarehouseConfig)
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)

    # Market calendar
    market_open_time: str = "09:15"
    market_close_time: str = "15:30"
    timezone: str = "Asia/Kolkata"

    # API versioning
    api_version: str = "v1"


# Singleton config instance
CONFIG = AppConfig()
