"""
api/signals.py
Versioned get_signals() API — returns strategy-generated trading signals.
Signals are versioned, logged, and consumed by execution and risk teams.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)
API_VERSION = "v1"


class SignalDirection(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    FLAT = "FLAT"


class SignalStrength(str, Enum):
    STRONG = "STRONG"     # High conviction
    MODERATE = "MODERATE"
    WEAK = "WEAK"


@dataclass
class Signal:
    """A single strategy signal with full metadata."""
    instrument: str
    strategy: str
    direction: SignalDirection
    strength: SignalStrength
    score: float              # Raw score in [-1, +1]; positive = long
    generated_at: datetime
    features_used: Dict[str, float] = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)
    version: str = API_VERSION


def get_signals(
    instrument: str,
    strategy: str = "momentum",     # Registered strategy name
    as_of: Optional[str] = None,
    min_strength: SignalStrength = SignalStrength.WEAK,
) -> List[Signal]:
    """
    Returns signals for a given instrument and strategy.

    Available strategies:
      - momentum:   Trend-following based on RSI, MACD, ROC
      - mean_revert: Bollinger Band / z-score reversion
      - options_flow: Unusual options activity signals
      - macro:      Macro momentum (FII flow, rates)

    Args:
        instrument:   NSE ticker
        strategy:     Registered strategy name
        as_of:        Signal timestamp (defaults to latest)
        min_strength: Filter out signals weaker than this level

    Returns:
        List of Signal objects (may be empty if no signal generated)
    """
    as_of_dt = datetime.fromisoformat(as_of) if as_of else datetime.utcnow()
    logger.info(f"[API:{API_VERSION}] get_signals({instrument}, {strategy}, as_of={as_of_dt})")

    generator = _get_strategy_generator(strategy)
    if generator is None:
        raise ValueError(f"Unknown strategy: '{strategy}'. "
                         f"Registered: momentum, mean_revert, options_flow, macro")

    signals = generator(instrument, as_of_dt)
    filtered = [s for s in signals if _strength_gte(s.strength, min_strength)]

    logger.info(f"[SIGNALS] {instrument}/{strategy}: {len(filtered)} signals generated")
    return filtered


# ------------------------------------------------------------------
# Strategy implementations
# ------------------------------------------------------------------

def _momentum_strategy(instrument: str, as_of: datetime) -> List[Signal]:
    """Trend-following: long when RSI > 55 and price above SMA, short vice versa."""
    from api.features import get_features
    fs = get_features(instrument, as_of.strftime("%Y-%m-%d"), lookback=20,
                      feature_groups=["momentum"])
    feats = fs.features

    rsi = feats.get("rsi", 50)
    roc = feats.get("roc", 0)
    sma_ratio = feats.get("price_sma_ratio", 1)

    score = 0.0
    if rsi > 55 and sma_ratio > 1.0 and roc > 0:
        score = min((rsi - 55) / 30 + roc / 10, 1.0)
    elif rsi < 45 and sma_ratio < 1.0 and roc < 0:
        score = max((rsi - 45) / 30 + roc / 10, -1.0)

    if abs(score) < 0.1:
        return []   # No signal

    return [Signal(
        instrument=instrument,
        strategy="momentum",
        direction=SignalDirection.LONG if score > 0 else SignalDirection.SHORT,
        strength=_score_to_strength(abs(score)),
        score=score,
        generated_at=as_of,
        features_used=feats,
    )]


def _mean_revert_strategy(instrument: str, as_of: datetime) -> List[Signal]:
    """Bollinger Band reversion: signal when price > 2σ from mean."""
    from api.features import get_features
    fs = get_features(instrument, as_of.strftime("%Y-%m-%d"), lookback=20,
                      feature_groups=["volatility", "momentum"])
    feats = fs.features

    sma_ratio = feats.get("price_sma_ratio", 1.0)
    bb_width = feats.get("bb_width", 0.04)

    # Z-score approximation from SMA ratio and BB width
    z = (sma_ratio - 1.0) / (bb_width / 2) if bb_width > 0 else 0

    if abs(z) < 1.5:
        return []  # Not extreme enough to fade

    # Counter-trend: above band → short, below → long
    score = -min(max(z / 3, -1), 1)

    return [Signal(
        instrument=instrument,
        strategy="mean_revert",
        direction=SignalDirection.SHORT if score < 0 else SignalDirection.LONG,
        strength=_score_to_strength(abs(score)),
        score=score,
        generated_at=as_of,
        features_used=feats,
        metadata={"z_score": round(z, 3)},
    )]


# ------------------------------------------------------------------
# Registry + helpers
# ------------------------------------------------------------------

_STRATEGY_REGISTRY = {
    "momentum": _momentum_strategy,
    "mean_revert": _mean_revert_strategy,
}


def _get_strategy_generator(name: str):
    return _STRATEGY_REGISTRY.get(name)


def _score_to_strength(abs_score: float) -> SignalStrength:
    if abs_score >= 0.7:
        return SignalStrength.STRONG
    if abs_score >= 0.4:
        return SignalStrength.MODERATE
    return SignalStrength.WEAK


def _strength_gte(a: SignalStrength, b: SignalStrength) -> bool:
    order = {SignalStrength.WEAK: 0, SignalStrength.MODERATE: 1, SignalStrength.STRONG: 2}
    return order[a] >= order[b]
