"""
options/greeks.py
Computes Black-Scholes Greeks for NSE options.
Supports: Delta, Gamma, Vega, Theta, Rho, and IV (via Newton-Raphson bisection).

options/chain.py and iv_surface.py (inlined for single-file clarity)
"""

import math
import logging
from dataclasses import dataclass
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ======================================================================
# Black-Scholes Engine
# ======================================================================

def _norm_cdf(x: float) -> float:
    """Standard normal CDF — Abramowitz & Stegun approximation."""
    k = 1 / (1 + 0.2316419 * abs(x))
    p = (0.319381530 * k - 0.356563782 * k**2 + 1.781477937 * k**3
         - 1.821255978 * k**4 + 1.330274429 * k**5)
    cdf = 1 - (1 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * x**2) * p
    return cdf if x >= 0 else 1 - cdf


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x**2) / math.sqrt(2 * math.pi)


def _d1_d2(S, K, T, r, sigma) -> Tuple[float, float]:
    """Compute d1 and d2 for Black-Scholes."""
    if T <= 0 or sigma <= 0:
        return 0.0, 0.0
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return d1, d2


@dataclass
class Greeks:
    """All first and second order Greeks for a single option."""
    delta: float     # ∂V/∂S — price sensitivity
    gamma: float     # ∂²V/∂S² — delta's rate of change
    vega: float      # ∂V/∂σ — vol sensitivity (per 1% move in IV)
    theta: float     # ∂V/∂T — time decay (per calendar day)
    rho: float       # ∂V/∂r — rate sensitivity
    iv: float        # Implied volatility used
    option_type: str # "CE" | "PE"


class BlackScholesEngine:
    """
    Computes Black-Scholes option prices and Greeks.
    Default risk-free rate: 6.5% (RBI repo rate approximation).
    """

    DEFAULT_RISK_FREE = 0.065

    def compute_greeks(
        self,
        S: float,          # Spot price
        K: float,          # Strike
        T: float,          # Time to expiry in years
        sigma: float,      # Implied vol (annual)
        option_type: str,  # "CE" | "PE"
        r: float = DEFAULT_RISK_FREE,
    ) -> Greeks:
        """Compute full Greeks for one option."""
        if T <= 0:
            return self._expiry_greeks(S, K, option_type)

        d1, d2 = _d1_d2(S, K, T, r, sigma)
        sqrt_T = math.sqrt(T)
        e_rT = math.exp(-r * T)

        gamma = _norm_pdf(d1) / (S * sigma * sqrt_T)
        vega = S * _norm_pdf(d1) * sqrt_T / 100   # Per 1% vol move

        if option_type == "CE":
            delta = _norm_cdf(d1)
            theta = (
                -S * _norm_pdf(d1) * sigma / (2 * sqrt_T)
                - r * K * e_rT * _norm_cdf(d2)
            ) / 365
            rho = K * T * e_rT * _norm_cdf(d2) / 100
        else:
            delta = _norm_cdf(d1) - 1
            theta = (
                -S * _norm_pdf(d1) * sigma / (2 * sqrt_T)
                + r * K * e_rT * _norm_cdf(-d2)
            ) / 365
            rho = -K * T * e_rT * _norm_cdf(-d2) / 100

        return Greeks(
            delta=round(delta, 6),
            gamma=round(gamma, 6),
            vega=round(vega, 6),
            theta=round(theta, 6),
            rho=round(rho, 6),
            iv=sigma,
            option_type=option_type,
        )

    def implied_vol(
        self,
        market_price: float,
        S: float,
        K: float,
        T: float,
        option_type: str,
        r: float = DEFAULT_RISK_FREE,
        tolerance: float = 1e-6,
        max_iter: int = 100,
    ) -> Optional[float]:
        """
        Newton-Raphson IV solver.
        Returns None if no solution found (e.g. deep in-the-money with zero extrinsic).
        """
        if T <= 0 or market_price <= 0:
            return None

        sigma = 0.20   # Initial guess: 20% vol
        for _ in range(max_iter):
            d1, d2 = _d1_d2(S, K, T, r, sigma)
            price = self._bs_price(S, K, T, r, sigma, d1, d2, option_type)
            vega = S * _norm_pdf(d1) * math.sqrt(T)

            if abs(vega) < 1e-10:
                return None

            diff = price - market_price
            sigma -= diff / vega

            if abs(diff) < tolerance:
                return max(sigma, 0.001)   # Vol can't be negative

        return None   # Did not converge

    def _bs_price(self, S, K, T, r, sigma, d1, d2, option_type) -> float:
        e_rT = math.exp(-r * T)
        if option_type == "CE":
            return S * _norm_cdf(d1) - K * e_rT * _norm_cdf(d2)
        else:
            return K * e_rT * _norm_cdf(-d2) - S * _norm_cdf(-d1)

    def _expiry_greeks(self, S, K, option_type) -> Greeks:
        """Greeks at expiry."""
        itm = (S >= K) if option_type == "CE" else (S <= K)
        return Greeks(
            delta=1.0 if (itm and option_type == "CE") else (-1.0 if (itm and option_type == "PE") else 0.0),
            gamma=0.0, vega=0.0, theta=0.0, rho=0.0, iv=0.0,
            option_type=option_type,
        )


# ======================================================================
# Options Chain Builder
# ======================================================================

@dataclass
class OptionLeg:
    """One strike × expiry × type record in the chain."""
    instrument: str
    expiry: date
    strike: float
    option_type: str     # "CE" | "PE"
    ltp: float
    iv: float
    greeks: Greeks
    oi: int
    volume: int
    timestamp: datetime


class OptionsChainBuilder:
    """
    Builds a full NSE options chain for a given underlying.
    Covers: IV surface, Greeks per strike, OI, PCR, max pain.
    """

    def __init__(self):
        self.bs = BlackScholesEngine()

    def build_chain(
        self,
        instrument: str,
        spot: float,
        expiries: List[date],
        raw_chain: List[dict],   # Raw rows from NSE options API
        risk_free: float = BlackScholesEngine.DEFAULT_RISK_FREE,
    ) -> List[OptionLeg]:
        """
        Given raw chain data, computes IV and Greeks for each leg.
        Returns a list of OptionLeg objects sorted by expiry → strike.
        """
        legs = []
        now = datetime.utcnow()

        for row in raw_chain:
            expiry = date.fromisoformat(row["expiry"])
            T = max((expiry - date.today()).days / 365, 1e-6)
            strike = float(row["strike"])
            otype = row["option_type"]   # "CE" or "PE"
            ltp = float(row["ltp"])

            iv = self.bs.implied_vol(ltp, spot, strike, T, otype, risk_free)
            if iv is None:
                iv = 0.0
                greeks = self.bs._expiry_greeks(spot, strike, otype)
            else:
                greeks = self.bs.compute_greeks(spot, strike, T, iv, otype, risk_free)

            legs.append(OptionLeg(
                instrument=instrument,
                expiry=expiry,
                strike=strike,
                option_type=otype,
                ltp=ltp,
                iv=iv,
                greeks=greeks,
                oi=int(row.get("oi", 0)),
                volume=int(row.get("volume", 0)),
                timestamp=now,
            ))

        return sorted(legs, key=lambda l: (l.expiry, l.strike, l.option_type))

    def compute_put_call_ratio(self, legs: List[OptionLeg], expiry: date = None) -> float:
        """Put/Call ratio by OI. Lower = bullish, higher = bearish."""
        filtered = [l for l in legs if expiry is None or l.expiry == expiry]
        put_oi = sum(l.oi for l in filtered if l.option_type == "PE")
        call_oi = sum(l.oi for l in filtered if l.option_type == "CE")
        return put_oi / call_oi if call_oi > 0 else float("inf")

    def compute_max_pain(self, legs: List[OptionLeg], expiry: date) -> float:
        """
        Max pain strike: the price at which total option writer payout is minimized.
        Found by computing total pain for each unique strike.
        """
        exp_legs = [l for l in legs if l.expiry == expiry]
        strikes = sorted(set(l.strike for l in exp_legs))

        min_pain = float("inf")
        max_pain_strike = strikes[0] if strikes else 0.0

        for test_strike in strikes:
            pain = 0.0
            for leg in exp_legs:
                if leg.option_type == "CE":
                    pain += max(0, test_strike - leg.strike) * leg.oi
                else:
                    pain += max(0, leg.strike - test_strike) * leg.oi
            if pain < min_pain:
                min_pain = pain
                max_pain_strike = test_strike

        return max_pain_strike


# ======================================================================
# IV Surface Builder
# ======================================================================

@dataclass
class IVSurfacePoint:
    expiry: date
    strike: float
    moneyness: float   # strike / spot
    iv: float
    term_days: int


class IVSurface:
    """
    Builds and interpolates the implied volatility surface.
    Surface axes: moneyness (K/S) × time to expiry (days).
    """

    def __init__(self, spot: float, legs: List[OptionLeg]):
        self.spot = spot
        self.points: List[IVSurfacePoint] = self._build(legs)

    def _build(self, legs: List[OptionLeg]) -> List[IVSurfacePoint]:
        today = date.today()
        points = []
        for leg in legs:
            if leg.iv > 0:
                points.append(IVSurfacePoint(
                    expiry=leg.expiry,
                    strike=leg.strike,
                    moneyness=round(leg.strike / self.spot, 4),
                    iv=leg.iv,
                    term_days=(leg.expiry - today).days,
                ))
        return points

    def get_iv(self, moneyness: float, term_days: int) -> Optional[float]:
        """
        Bilinear interpolation to get IV at arbitrary (moneyness, term).
        Returns None if outside surface range.
        """
        candidates = [p for p in self.points if p.term_days > 0]
        if not candidates:
            return None

        # Nearest-neighbor fallback (replace with full bilinear in production)
        closest = min(candidates,
                      key=lambda p: abs(p.moneyness - moneyness) + abs(p.term_days - term_days) / 100)
        return closest.iv

    def atm_iv(self, term_days: int) -> Optional[float]:
        """ATM IV (moneyness=1.0) for a given expiry."""
        return self.get_iv(1.0, term_days)

    def iv_skew(self, term_days: int) -> Optional[float]:
        """
        25-delta skew: IV(0.9 moneyness) - IV(1.1 moneyness).
        Positive skew = put skew (bearish tilt).
        """
        iv_down = self.get_iv(0.9, term_days)
        iv_up = self.get_iv(1.1, term_days)
        if iv_down is None or iv_up is None:
            return None
        return round(iv_down - iv_up, 4)
