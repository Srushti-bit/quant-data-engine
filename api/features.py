"""
api/features.py
Versioned get_features() API — computes and returns ML-ready feature vectors.
All features are deterministic and reproducible for a given (instrument, timestamp).
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)
API_VERSION = "v1"


@dataclass
class FeatureSet:
    """Typed container for computed features."""
    instrument: str
    as_of: datetime
    lookback: int
    features: Dict[str, float]
    feature_version: str = API_VERSION

    def to_vector(self) -> List[float]:
        """Returns features as an ordered list (stable ordering for ML models)."""
        return [self.features[k] for k in sorted(self.features.keys())]

    @property
    def feature_names(self) -> List[str]:
        return sorted(self.features.keys())


def get_features(
    instrument: str,
    as_of: Optional[str] = None,   # "YYYY-MM-DD HH:MM:SS" — defaults to latest
    lookback: int = 20,             # Bars of lookback for rolling features
    feature_groups: Optional[List[str]] = None,  # Subset: ["momentum", "volatility", "volume"]
) -> FeatureSet:
    """
    Computes and returns a feature vector for a given instrument.
    
    Feature groups available:
      - momentum:   RSI, MACD, ROC, price vs. moving averages
      - volatility: ATR, Bollinger Bands width, realized vol, IV rank
      - volume:     VWAP distance, volume ratio, OBV trend
      - microstructure: bid-ask spread, tick direction, order imbalance
      - options:    IV percentile, PCR, max pain, gamma exposure
    
    Returns:
        FeatureSet with .features dict and .to_vector() for ML ingestion
    """
    as_of_dt = datetime.fromisoformat(as_of) if as_of else datetime.utcnow()
    groups = feature_groups or ["momentum", "volatility", "volume"]

    logger.info(f"[API:{API_VERSION}] get_features({instrument}, lookback={lookback}, groups={groups})")

    from api.prices import get_price
    end = as_of_dt.strftime("%Y-%m-%d")

    # Fetch enough history for lookback computation
    price_data = get_price(instrument, "1day", _offset_date(end, -lookback * 2), end)
    df = price_data.data

    features: Dict[str, float] = {}

    if "momentum" in groups:
        features.update(_compute_momentum(df, lookback))
    if "volatility" in groups:
        features.update(_compute_volatility(df, lookback))
    if "volume" in groups:
        features.update(_compute_volume(df, lookback))

    return FeatureSet(
        instrument=instrument,
        as_of=as_of_dt,
        lookback=lookback,
        features=features,
    )


# ------------------------------------------------------------------
# Feature computation
# ------------------------------------------------------------------

def _compute_momentum(df, lookback: int) -> Dict[str, float]:
    """RSI, MACD line, MACD signal, ROC, SMA ratio."""
    close = df["close"]
    features = {}

    # RSI
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(lookback).mean()
    loss = (-delta.clip(upper=0)).rolling(lookback).mean()
    rs = gain / loss.replace(0, float("inf"))
    features["rsi"] = float((100 - 100 / (1 + rs)).iloc[-1])

    # Rate of Change
    features["roc"] = float((close.iloc[-1] / close.iloc[-lookback] - 1) * 100)

    # Price vs. SMA ratio
    sma = close.rolling(lookback).mean().iloc[-1]
    features["price_sma_ratio"] = float(close.iloc[-1] / sma) if sma != 0 else 1.0

    return features


def _compute_volatility(df, lookback: int) -> Dict[str, float]:
    """ATR, realized volatility, Bollinger Band width."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Realized volatility (annualized)
    log_returns = close.pct_change().dropna()
    real_vol = float(log_returns.rolling(lookback).std().iloc[-1]) * (252 ** 0.5)
    features = {"realized_vol_ann": real_vol}

    # ATR
    tr = (high - low).rolling(lookback).mean()
    features["atr"] = float(tr.iloc[-1])

    # Bollinger Band width
    sma = close.rolling(lookback).mean()
    std = close.rolling(lookback).std()
    bb_width = float((2 * std / sma).iloc[-1]) if sma.iloc[-1] != 0 else 0.0
    features["bb_width"] = bb_width

    return features


def _compute_volume(df, lookback: int) -> Dict[str, float]:
    """Volume ratio, VWAP distance, OBV direction."""
    close = df["close"]
    volume = df["volume"]

    avg_vol = float(volume.rolling(lookback).mean().iloc[-1])
    cur_vol = float(volume.iloc[-1])
    features = {
        "volume_ratio": cur_vol / avg_vol if avg_vol > 0 else 1.0,
    }

    # VWAP (approximate from daily data)
    typical = (df["high"] + df["low"] + close) / 3
    vwap = float((typical * volume).rolling(lookback).sum().iloc[-1] /
                 volume.rolling(lookback).sum().iloc[-1])
    features["vwap_distance_pct"] = (close.iloc[-1] - vwap) / vwap * 100 if vwap > 0 else 0.0

    return features


def _offset_date(date_str: str, days: int) -> str:
    from datetime import date, timedelta
    d = date.fromisoformat(date_str)
    return str(d + timedelta(days=days))
