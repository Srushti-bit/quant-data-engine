# Quant Data Engine

A production-grade data infrastructure layer for quantitative trading — real-time ingestion, historical storage, data quality, and clean access interfaces for strategy and ML teams.

## Architecture

```
quant_data_engine/
├── ingestion/          # Real-time & batch ingestion pipelines
│   ├── market_data.py      # Market data (OHLCV, tick)
│   ├── alternative_data.py # Alt data (news, sentiment, macro)
│   ├── broker_data.py      # Broker feeds (orders, positions)
│   └── pipeline.py         # Orchestration (batch + streaming)
├── warehouse/          # Time-series warehouse
│   ├── schema.py           # Partitioning schema
│   ├── writer.py           # Append-only writes
│   └── reader.py           # Fast backtest reads
├── api/                # Clean data access APIs
│   ├── prices.py           # get_price()
│   ├── features.py         # get_features()
│   └── signals.py          # get_signals()
├── validation/         # Data quality & anomaly detection
│   ├── normalizer.py       # Normalization & corporate actions
│   ├── anomaly.py          # Bad ticks, stale data detection
│   └── reconciliation.py   # OI reconciliation
├── options/            # NSE Options Chain
│   ├── chain.py            # Options chain builder
│   ├── greeks.py           # Delta, Gamma, Vega, Theta, Rho
│   ├── iv_surface.py       # Implied volatility surface
│   └── futures.py          # Futures rollover logic
├── monitoring/         # Alerting & observability
│   ├── health.py           # Data freshness & completeness
│   ├── latency.py          # Latency tracker
│   └── alerts.py           # Alert dispatcher
├── config/
│   └── settings.py         # Centralized config
└── tests/              # Unit tests for all modules
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the full pipeline
python -m ingestion.pipeline --mode streaming

# Access the API
from api.prices import get_price
from api.features import get_features
from api.signals import get_signals

price = get_price("NIFTY", "1min", "2024-01-01", "2024-03-31")
features = get_features("RELIANCE", lookback=20)
signals = get_signals("BANKNIFTY", strategy="momentum")
```

## Key Design Principles

- **Zero tolerance for unreliability** — every write is validated before storage
- **Append-only writes** — immutable historical record, no silent overwrites
- **Versioned APIs** — strategy and ML teams get stable, typed interfaces
- **Instrument × Timeframe × Datatype partitioning** — sub-millisecond backtest reads
- **Idempotent ingestion** — re-running pipelines never duplicates data
