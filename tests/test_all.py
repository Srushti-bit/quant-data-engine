"""
tests/test_all.py
Unit tests covering all major modules of the Quant Data Engine.
Run with: python -m pytest tests/ -v
"""

import math
import pytest
from datetime import datetime, date, timedelta


# ======================================================================
# Test: Tick validation
# ======================================================================

class TestTickValidation:
    def _make_tick(self, **kwargs):
        from ingestion.market_data import Tick
        defaults = dict(
            instrument="NIFTY",
            timestamp=datetime.utcnow(),
            ltp=22000.0,
            volume=100,
            bid=21999.0,
            ask=22001.0,
        )
        defaults.update(kwargs)
        return Tick(**defaults)

    def test_valid_tick(self):
        tick = self._make_tick()
        assert tick.is_valid()

    def test_zero_price_invalid(self):
        tick = self._make_tick(ltp=0.0)
        assert not tick.is_valid()

    def test_negative_volume_invalid(self):
        tick = self._make_tick(volume=-1)
        assert not tick.is_valid()

    def test_crossed_quote_invalid(self):
        tick = self._make_tick(bid=22002.0, ask=22000.0)
        assert not tick.is_valid()

    def test_zero_bid_invalid(self):
        tick = self._make_tick(bid=0.0)
        assert not tick.is_valid()


# ======================================================================
# Test: OHLCV validation
# ======================================================================

class TestOHLCVValidation:
    def _make_candle(self, **kwargs):
        from ingestion.market_data import OHLCV
        defaults = dict(
            instrument="RELIANCE",
            timeframe="1day",
            timestamp=datetime.utcnow(),
            open=2800.0, high=2850.0, low=2780.0, close=2820.0,
            volume=1_000_000,
        )
        defaults.update(kwargs)
        return OHLCV(**defaults)

    def test_valid_candle(self):
        assert self._make_candle().is_valid()

    def test_low_above_high_invalid(self):
        assert not self._make_candle(low=2900.0, high=2800.0).is_valid()

    def test_open_above_high_invalid(self):
        assert not self._make_candle(open=2900.0, high=2850.0).is_valid()

    def test_close_below_low_invalid(self):
        assert not self._make_candle(close=2700.0, low=2780.0).is_valid()

    def test_zero_volume_valid(self):
        # Zero volume candles are allowed (auction sessions)
        assert self._make_candle(volume=0).is_valid()


# ======================================================================
# Test: Anomaly Detection
# ======================================================================

class TestAnomalyDetector:
    def _make_tick(self, instrument="NIFTY", ltp=22000.0, volume=1000, ts=None):
        from ingestion.market_data import Tick
        return Tick(
            instrument=instrument,
            timestamp=ts or datetime.utcnow(),
            ltp=ltp, volume=volume, bid=ltp - 1, ask=ltp + 1,
        )

    def test_no_issues_first_tick(self):
        from validation.anomaly import AnomalyDetector
        detector = AnomalyDetector()
        tick = self._make_tick()
        issues = detector.check_tick(tick)
        assert len(issues) == 0

    def test_price_spike_detected(self):
        from validation.anomaly import AnomalyDetector
        detector = AnomalyDetector()
        # Prime with a normal tick
        detector.check_tick(self._make_tick(ltp=22000.0))
        # Now send a massive spike
        spike_tick = self._make_tick(ltp=30000.0)   # +36% spike
        issues = detector.check_tick(spike_tick)
        assert any(i.code == "PRICE_SPIKE" for i in issues)

    def test_crossed_quote_detected(self):
        from validation.anomaly import AnomalyDetector
        from ingestion.market_data import Tick
        detector = AnomalyDetector()
        tick = Tick(
            instrument="NIFTY",
            timestamp=datetime.utcnow(),
            ltp=22000.0, volume=100,
            bid=22005.0, ask=22000.0,    # Crossed
        )
        issues = detector.check_tick(tick)
        assert any(i.code == "CROSSED_QUOTE" for i in issues)

    def test_normal_tick_no_issues(self):
        from validation.anomaly import AnomalyDetector
        detector = AnomalyDetector()
        for price in [22000, 22005, 22010, 22008]:
            detector.check_tick(self._make_tick(ltp=float(price)))
        # Small move — no issues
        issues = detector.check_tick(self._make_tick(ltp=22012.0))
        assert not any(i.severity == "critical" for i in issues)


# ======================================================================
# Test: Black-Scholes Greeks
# ======================================================================

class TestBlackScholes:
    def setup_method(self):
        from options.greeks import BlackScholesEngine
        self.bs = BlackScholesEngine()

    def test_call_delta_between_0_and_1(self):
        g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type="CE")
        assert 0 < g.delta < 1

    def test_put_delta_between_minus1_and_0(self):
        g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type="PE")
        assert -1 < g.delta < 0

    def test_put_call_parity_delta(self):
        """call_delta - put_delta ≈ 1 (put delta is negative, so difference = 1)."""
        call_g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type="CE")
        put_g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type="PE")
        assert abs(call_g.delta - put_g.delta - 1) < 0.01

    def test_gamma_always_positive(self):
        for otype in ("CE", "PE"):
            g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type=otype)
            assert g.gamma > 0

    def test_vega_always_positive(self):
        for otype in ("CE", "PE"):
            g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type=otype)
            assert g.vega > 0

    def test_theta_always_negative(self):
        """Options lose value over time (theta < 0)."""
        for otype in ("CE", "PE"):
            g = self.bs.compute_greeks(S=100, K=100, T=0.25, sigma=0.2, option_type=otype)
            assert g.theta < 0

    def test_iv_round_trip(self):
        """Price an option, then back out the IV — should match original sigma."""
        S, K, T, sigma = 22000.0, 22000.0, 0.1, 0.18
        d1 = (math.log(S / K) + (0.065 + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)

        def norm_cdf(x):
            from options.greeks import _norm_cdf
            return _norm_cdf(x)

        market_price = (S * norm_cdf(d1) - K * math.exp(-0.065 * T) * norm_cdf(d2))
        recovered_iv = self.bs.implied_vol(market_price, S, K, T, "CE")
        assert recovered_iv is not None
        assert abs(recovered_iv - sigma) < 0.001


# ======================================================================
# Test: Futures Rollover
# ======================================================================

class TestFuturesRollover:
    def setup_method(self):
        from options.futures import FuturesRollover
        self.roller = FuturesRollover()

    def test_last_thursday_calculation(self):
        # Jan 2024 last Thursday = Jan 25
        expiry = self.roller.get_nse_expiry(2024, 1)
        assert expiry == date(2024, 1, 25)
        assert expiry.weekday() == 3   # Thursday

    def test_last_thursday_december(self):
        # Dec 2024 last Thursday
        expiry = self.roller.get_nse_expiry(2024, 12)
        assert expiry.weekday() == 3

    def test_rollover_window_detection(self):
        expiry = date.today() + timedelta(days=3)
        assert self.roller.is_rollover_window(date.today(), expiry)

    def test_outside_rollover_window(self):
        expiry = date.today() + timedelta(days=20)
        assert not self.roller.is_rollover_window(date.today(), expiry)

    def test_rollover_detected_when_near_oi_low(self):
        from options.futures import FuturesContract, FuturesRollover
        roller = FuturesRollover()
        near = FuturesContract("NIFTY", date(2024, 1, 25), 22000.0, oi=10_000, volume=50000, timestamp=date.today())
        next_ = FuturesContract("NIFTY", date(2024, 2, 29), 22050.0, oi=90_000, volume=120000, timestamp=date.today())
        total_oi = near.oi + next_.oi  # 100_000 total, near = 10%

        event = roller.detect_rollover(near, next_, total_oi)
        assert event is not None
        assert event.near_oi_pct < roller.ROLLOVER_OI_THRESHOLD

    def test_no_rollover_when_near_oi_high(self):
        from options.futures import FuturesContract
        near = FuturesContract("NIFTY", date(2024, 1, 25), 22000.0, oi=70_000, volume=200000, timestamp=date.today())
        next_ = FuturesContract("NIFTY", date(2024, 2, 29), 22050.0, oi=30_000, volume=80000, timestamp=date.today())
        event = self.roller.detect_rollover(near, next_, 100_000)
        assert event is None


# ======================================================================
# Test: OI Reconciliation
# ======================================================================

class TestOIReconciliation:
    def setup_method(self):
        from validation.normalizer import OIReconciler
        self.reconciler = OIReconciler()

    def test_perfect_match_passes(self):
        oi = {"NIFTY_22000_CE": 50000, "NIFTY_22000_PE": 45000}
        result = self.reconciler.reconcile("NIFTY", broker_oi=oi, exchange_oi=oi)
        assert result.passed
        assert result.match_pct == 100.0
        assert len(result.discrepancies) == 0

    def test_large_discrepancy_fails(self):
        broker = {"NIFTY_22000_CE": 10000}
        exchange = {"NIFTY_22000_CE": 50000}   # 80% mismatch
        result = self.reconciler.reconcile("NIFTY", broker_oi=broker, exchange_oi=exchange)
        assert not result.passed
        assert len(result.discrepancies) > 0

    def test_small_discrepancy_passes(self):
        broker = {"NIFTY_22000_CE": 49800}
        exchange = {"NIFTY_22000_CE": 50000}   # 0.4% off — within tolerance
        result = self.reconciler.reconcile("NIFTY", broker_oi=broker, exchange_oi=exchange)
        assert result.passed


# ======================================================================
# Test: Latency Tracker
# ======================================================================

class TestLatencyTracker:
    def test_records_and_returns_elapsed(self):
        from monitoring.health import LatencyTracker
        tracker = LatencyTracker()
        for _ in range(10):
            start = tracker.start()
            ms = tracker.end(start, instrument="NIFTY")
            assert ms >= 0

    def test_percentile_returns_value(self):
        from monitoring.health import LatencyTracker
        tracker = LatencyTracker()
        for i in range(100):
            start = tracker.start()
            tracker.end(start, "NIFTY")
        p95 = tracker.percentile("NIFTY", 95)
        assert p95 is not None
        assert p95 >= 0

    def test_summary_keys_present(self):
        from monitoring.health import LatencyTracker
        tracker = LatencyTracker()
        for _ in range(50):
            s = tracker.start()
            tracker.end(s, "RELIANCE")
        summary = tracker.summary("RELIANCE")
        assert all(k in summary for k in ["count", "min_ms", "median_ms", "p95_ms", "max_ms"])


# ======================================================================
# Test: Partition Key
# ======================================================================

class TestPartitionKey:
    def test_path_structure(self):
        from warehouse.schema import PartitionKey
        from pathlib import Path
        key = PartitionKey(instrument="NIFTY", timeframe="1min", datatype="ohlcv")
        path = key.to_path(Path("/data/warehouse"))
        assert str(path) == "/data/warehouse/NIFTY/1min/ohlcv"

    def test_str_representation(self):
        from warehouse.schema import PartitionKey
        key = PartitionKey("BANKNIFTY", "1day", "tick")
        assert str(key) == "BANKNIFTY/1day/tick"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
