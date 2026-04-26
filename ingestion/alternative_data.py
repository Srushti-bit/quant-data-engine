"""
ingestion/alternative_data.py
Ingestion for alternative data sources: news sentiment, macro indicators,
FII/DII flows, corporate events, and social sentiment.
"""

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class NewsEvent:
    instrument: str           # Ticker affected (empty string = market-wide)
    timestamp: datetime
    headline: str
    source: str               # "NSE_Annoucement", "Reuters", "Bloomberg", etc.
    sentiment_score: float    # -1.0 (bearish) to +1.0 (bullish)
    category: str             # "earnings", "management", "macro", "regulatory"
    raw_url: Optional[str] = None


@dataclass
class MacroIndicator:
    name: str                 # "CPI", "GDP", "RBI_Rate", "USD_INR"
    timestamp: datetime
    value: float
    previous_value: float
    surprise_pct: float       # (actual - estimate) / |estimate| * 100


@dataclass
class FIIDIIFlow:
    date: datetime
    fii_net_buy: float        # in crores
    dii_net_buy: float
    segment: str              # "cash", "futures", "options"


class AlternativeDataIngester:
    """Fetches and normalizes alternative data for strategy enrichment."""

    def fetch_news(self, instrument: str, lookback_days: int = 7) -> List[NewsEvent]:
        """
        Pulls news events for an instrument from registered news sources.
        Applies NLP sentiment scoring via the scoring service.
        """
        logger.info(f"Fetching news for {instrument}, last {lookback_days} days")
        raw_items = self._pull_news_api(instrument, lookback_days)
        events = [self._parse_news(item) for item in raw_items]
        logger.info(f"Fetched {len(events)} news events for {instrument}")
        return events

    def fetch_macro(self, indicators: List[str]) -> List[MacroIndicator]:
        """Fetches latest macro data points for the given indicator names."""
        results = []
        for name in indicators:
            raw = self._pull_macro_api(name)
            if raw:
                results.append(self._parse_macro(raw))
        return results

    def fetch_fii_dii(self, days: int = 30) -> List[FIIDIIFlow]:
        """Fetches FII/DII flow data from NSE/SEBI sources."""
        raw = self._pull_fii_dii_api(days)
        return [self._parse_fii_dii(r) for r in raw]

    # --- Stubs (wire up real clients) ---

    def _pull_news_api(self, instrument, lookback_days) -> List[dict]:
        raise NotImplementedError

    def _pull_macro_api(self, name) -> Optional[dict]:
        raise NotImplementedError

    def _pull_fii_dii_api(self, days) -> List[dict]:
        raise NotImplementedError

    def _parse_news(self, raw: dict) -> NewsEvent:
        return NewsEvent(
            instrument=raw.get("ticker", ""),
            timestamp=datetime.fromisoformat(raw["timestamp"]),
            headline=raw["headline"],
            source=raw["source"],
            sentiment_score=float(raw.get("sentiment", 0.0)),
            category=raw.get("category", "general"),
            raw_url=raw.get("url"),
        )

    def _parse_macro(self, raw: dict) -> MacroIndicator:
        return MacroIndicator(
            name=raw["name"],
            timestamp=datetime.fromisoformat(raw["timestamp"]),
            value=float(raw["value"]),
            previous_value=float(raw["previous"]),
            surprise_pct=float(raw.get("surprise_pct", 0.0)),
        )

    def _parse_fii_dii(self, raw: dict) -> FIIDIIFlow:
        return FIIDIIFlow(
            date=datetime.fromisoformat(raw["date"]),
            fii_net_buy=float(raw["fii_net_buy"]),
            dii_net_buy=float(raw["dii_net_buy"]),
            segment=raw.get("segment", "cash"),
        )
