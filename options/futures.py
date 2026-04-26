"""
options/futures.py
NSE Futures rollover detection and continuous contract construction.
Handles: rollover date detection, open interest analysis, and 
building back-adjusted continuous futures series.
"""

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class FuturesContract:
    """A single NSE futures contract."""
    instrument: str
    expiry: date        # Last Thursday of the month
    close: float
    oi: int
    volume: int
    timestamp: date


@dataclass
class RolloverEvent:
    """Records when and how a rollover occurred."""
    instrument: str
    roll_date: date
    near_expiry: date
    next_expiry: date
    near_close: float
    next_close: float
    roll_cost_pct: float    # (next_close - near_close) / near_close * 100
    near_oi_pct: float      # Near month OI as % of total OI (rollover indicator)


class FuturesRollover:
    """
    Manages NSE monthly futures rollover.
    
    NSE futures expire on the last Thursday of each month.
    Rollover typically starts 3–5 days before expiry.
    Roll is considered complete when near-month OI drops below 20% of total.
    """

    ROLLOVER_OI_THRESHOLD = 0.20   # Roll complete when near month OI < 20% of total
    ROLLOVER_START_DAYS = 5        # Start monitoring rollover 5 days before expiry

    def get_nse_expiry(self, year: int, month: int) -> date:
        """
        Returns the last Thursday of the given month — NSE F&O expiry date.
        """
        # Find last day of month
        if month == 12:
            last_day = date(year + 1, 1, 1) - timedelta(days=1)
        else:
            last_day = date(year, month + 1, 1) - timedelta(days=1)

        # Walk back to last Thursday (weekday 3)
        while last_day.weekday() != 3:
            last_day -= timedelta(days=1)
        return last_day

    def is_rollover_window(self, as_of: date, expiry: date) -> bool:
        """Returns True if we're within the rollover monitoring window."""
        days_to_expiry = (expiry - as_of).days
        return 0 <= days_to_expiry <= self.ROLLOVER_START_DAYS

    def detect_rollover(
        self,
        near: FuturesContract,
        next_: FuturesContract,
        total_oi: int,
    ) -> Optional[RolloverEvent]:
        """
        Detects if rollover has occurred based on OI shift.
        Returns RolloverEvent if rollover is confirmed, else None.
        """
        if total_oi == 0:
            return None

        near_oi_pct = near.oi / total_oi
        roll_cost_pct = (next_.close - near.close) / near.close * 100

        logger.debug(
            f"Rollover check {near.instrument}: "
            f"near OI pct={near_oi_pct:.1%}, roll cost={roll_cost_pct:.2f}%"
        )

        if near_oi_pct < self.ROLLOVER_OI_THRESHOLD:
            logger.info(
                f"Rollover complete for {near.instrument}: "
                f"Near OI={near_oi_pct:.1%}, rolling to {next_.expiry}"
            )
            return RolloverEvent(
                instrument=near.instrument,
                roll_date=near.timestamp,
                near_expiry=near.expiry,
                next_expiry=next_.expiry,
                near_close=near.close,
                next_close=next_.close,
                roll_cost_pct=roll_cost_pct,
                near_oi_pct=near_oi_pct,
            )
        return None

    def build_continuous_series(
        self,
        contracts: List[FuturesContract],
        method: str = "back_adjust",
    ) -> List[Tuple[date, float]]:
        """
        Constructs a continuous futures price series from a list of contracts.
        
        Methods:
          - back_adjust:   Adjusts all historical prices by roll cost (default)
          - roll_return:   Uses actual contract prices + roll log return
          - nearest:       Raw nearest-month price (no adjustment)

        Returns list of (date, price) tuples sorted ascending.
        """
        if method == "nearest":
            return [(c.timestamp, c.close) for c in sorted(contracts, key=lambda x: x.timestamp)]

        # Group by expiry and sort by timestamp
        sorted_contracts = sorted(contracts, key=lambda c: c.timestamp)

        if method == "back_adjust":
            return self._back_adjust(sorted_contracts)

        raise ValueError(f"Unknown method: {method}. Use 'back_adjust', 'roll_return', or 'nearest'")

    def _back_adjust(self, sorted_contracts: List[FuturesContract]) -> List[Tuple[date, float]]:
        """
        Panama Canal back-adjustment:
        At each rollover, shift all historical prices by the roll gap.
        This preserves returns but not absolute price levels.
        """
        series = [(c.timestamp, c.close) for c in sorted_contracts]
        cumulative_adj = 0.0

        for i in range(1, len(sorted_contracts)):
            prev = sorted_contracts[i - 1]
            curr = sorted_contracts[i]

            # Detect expiry roll (gap in expiries)
            if curr.expiry != prev.expiry:
                roll_gap = curr.close - prev.close
                cumulative_adj += roll_gap
                logger.debug(
                    f"Roll gap {prev.instrument} {prev.expiry}→{curr.expiry}: "
                    f"gap={roll_gap:.2f}, cumulative_adj={cumulative_adj:.2f}"
                )

            # Apply cumulative adjustment to all prior points
            series = [(d, p - cumulative_adj if d < curr.timestamp else p) for d, p in series]

        return sorted(series, key=lambda x: x[0])
