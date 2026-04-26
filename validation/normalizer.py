"""
validation/normalizer.py
Normalizes raw market data: corporate actions (splits, bonuses, dividends),
unit conversions, and symbol mapping.

validation/reconciliation.py (inlined)
Open interest reconciliation between broker feeds and exchange data.
"""

import logging
from datetime import date
from typing import Dict, List, Optional, Tuple

from config.settings import CONFIG

logger = logging.getLogger(__name__)


# ======================================================================
# DataNormalizer
# ======================================================================

class DataNormalizer:
    """
    Applies corporate action adjustments and data normalization to
    ticks and OHLCV candles before they are written to the warehouse.
    """

    def __init__(self):
        # Cache of {instrument: [(ex_date, adjustment_factor), ...]}
        self._adjustment_cache: Dict[str, List[Tuple[date, float]]] = {}

    def normalize_tick(self, tick):
        """
        Normalize a tick in-place:
        1. Adjust for any corporate actions (splits/bonuses)
        2. Standardize instrument symbol (handle NSE symbol changes)
        3. Convert paisa → rupees if needed (some feeds send paisa)
        """
        tick.instrument = self._canonical_symbol(tick.instrument)
        factor = self._get_adjustment_factor(tick.instrument, tick.timestamp.date())
        if factor != 1.0:
            tick.ltp *= factor
            tick.bid *= factor
            tick.ask *= factor
            logger.debug(f"Applied adjustment factor {factor} to {tick.instrument} tick")
        return tick

    def normalize_ohlcv(self, candle):
        """
        Normalize an OHLCV candle:
        1. Apply split/bonus adjustment to all price columns
        2. Adjust volume inversely (split 2:1 → volume × 0.5)
        """
        candle.instrument = self._canonical_symbol(candle.instrument)
        factor = self._get_adjustment_factor(candle.instrument, candle.timestamp.date())

        if factor != 1.0:
            candle.open  *= factor
            candle.high  *= factor
            candle.low   *= factor
            candle.close *= factor
            # Volume adjusts inversely so total notional is preserved
            candle.volume = int(candle.volume / factor)
            logger.debug(f"Adjusted {candle.instrument} OHLCV by factor {factor}")

        return candle

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _canonical_symbol(self, symbol: str) -> str:
        """Normalize symbol aliases (e.g. NIFTY50 → NIFTY)."""
        aliases = {
            "NIFTY50": "NIFTY",
            "BANKNIFTY": "BANKNIFTY",
            "NIFTYBANK": "BANKNIFTY",
        }
        return aliases.get(symbol.upper(), symbol.upper())

    def _get_adjustment_factor(self, instrument: str, as_of: date) -> float:
        """
        Returns the cumulative price adjustment factor for all corporate
        actions that occurred after the given date (back-adjustment).
        Returns 1.0 if no adjustment needed.

        In production: fetch from corporate_actions table in warehouse.
        """
        actions = self._adjustment_cache.get(instrument, [])
        if not actions:
            actions = self._load_corporate_actions(instrument)
            self._adjustment_cache[instrument] = actions

        # Cumulative factor = product of all action factors after as_of
        factor = 1.0
        for ex_date, action_factor in actions:
            if ex_date > as_of:
                factor *= action_factor
        return factor

    def _load_corporate_actions(self, instrument: str) -> List[Tuple[date, float]]:
        """
        Loads corporate action history from the warehouse.
        Each entry: (ex_date, price_adjustment_factor)
        Example: 2:1 split → factor = 0.5 (prices halve going forward)
        """
        # In production: query warehouse corporate_actions table
        # For now: return empty (no adjustments)
        return []


# ======================================================================
# OI Reconciliation
# ======================================================================

class OIReconciler:
    """
    Reconciles open interest between broker data and NSE exchange data.
    Flags discrepancies above tolerance threshold.
    Handles rollover artifacts in futures OI.
    """

    def __init__(self):
        self.tolerance_pct = 100 - CONFIG.validation.min_oi_match_pct

    def reconcile(
        self,
        instrument: str,
        broker_oi: Dict[str, int],     # {contract_key: oi}
        exchange_oi: Dict[str, int],   # {contract_key: oi}
    ) -> "ReconciliationResult":
        """
        Compares broker OI against exchange OI for each contract.
        Returns a ReconciliationResult with match status and discrepancies.
        """
        discrepancies = []
        total_contracts = len(exchange_oi)
        matched = 0

        for contract, ex_oi in exchange_oi.items():
            br_oi = broker_oi.get(contract, 0)
            if ex_oi == 0:
                matched += 1
                continue

            diff_pct = abs(br_oi - ex_oi) / ex_oi * 100
            if diff_pct <= self.tolerance_pct:
                matched += 1
            else:
                discrepancies.append({
                    "contract": contract,
                    "broker_oi": br_oi,
                    "exchange_oi": ex_oi,
                    "diff_pct": round(diff_pct, 2),
                })
                logger.warning(
                    f"OI mismatch {instrument}/{contract}: "
                    f"broker={br_oi} exchange={ex_oi} diff={diff_pct:.1f}%"
                )

        match_pct = (matched / total_contracts * 100) if total_contracts > 0 else 100.0
        passed = match_pct >= CONFIG.validation.min_oi_match_pct

        if not passed:
            logger.error(
                f"OI reconciliation FAILED for {instrument}: "
                f"{match_pct:.1f}% match (required {CONFIG.validation.min_oi_match_pct}%)"
            )

        return ReconciliationResult(
            instrument=instrument,
            total_contracts=total_contracts,
            matched=matched,
            match_pct=match_pct,
            passed=passed,
            discrepancies=discrepancies,
        )


class ReconciliationResult:
    def __init__(self, instrument, total_contracts, matched, match_pct, passed, discrepancies):
        self.instrument = instrument
        self.total_contracts = total_contracts
        self.matched = matched
        self.match_pct = match_pct
        self.passed = passed
        self.discrepancies = discrepancies

    def __repr__(self):
        status = "PASS" if self.passed else "FAIL"
        return (f"ReconciliationResult({self.instrument}: {status} "
                f"{self.match_pct:.1f}% match, {len(self.discrepancies)} discrepancies)")
