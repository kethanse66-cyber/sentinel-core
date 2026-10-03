"""
Black-Scholes pricer + Greeks engine (Sec 2.2, baseline).
Rebuilt Oct 3 (prior container lost) — same formulas validated against
Dhan ATM NIFTY options before. European options, continuous dividend q=0
(index options, no dividend adjustment needed for NIFTY).
"""
from __future__ import annotations
import numpy as np
from scipy.stats import norm
from dataclasses import dataclass

N = norm.cdf
n = norm.pdf


def _d1_d2(S, K, sigma, tau, r=0.0):
    sigma = np.maximum(sigma, 1e-8)
    tau = np.maximum(tau, 1e-8)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return d1, d2


def bs_price(S, K, sigma, tau, r=0.0, is_call=True):
    d1, d2 = _d1_d2(S, K, sigma, tau, r)
    if is_call:
        return S * N(d1) - K * np.exp(-r * tau) * N(d2)
    return K * np.exp(-r * tau) * N(-d2) - S * N(-d1)


def bs_delta(S, K, sigma, tau, r=0.0, is_call=True):
    d1, _ = _d1_d2(S, K, sigma, tau, r)
    return N(d1) if is_call else N(d1) - 1.0


def bs_gamma(S, K, sigma, tau, r=0.0):
    d1, _ = _d1_d2(S, K, sigma, tau, r)
    sigma = np.maximum(sigma, 1e-8)
    tau = np.maximum(tau, 1e-8)
    return n(d1) / (S * sigma * np.sqrt(tau))


def bs_vega(S, K, sigma, tau, r=0.0):
    """Vega per 1.00 (100%) change in sigma. Divide by 100 for per-vol-point."""
    d1, _ = _d1_d2(S, K, sigma, tau, r)
    tau = np.maximum(tau, 1e-8)
    return S * n(d1) * np.sqrt(tau)


@dataclass
class OptionGreeks:
    symbol: str
    is_call: bool
    K: float
    tau: float          # years to expiry
    sigma: float         # option's own IV
    price: float
    delta: float         # per-contract, sign-adjusted for call/put
    gamma: float
    vega: float          # per 1 vol point (sigma move of 0.01)

    @classmethod
    def compute(cls, symbol, S, K, sigma, tau, r=0.0, is_call=True):
        return cls(
            symbol=symbol, is_call=is_call, K=K, tau=tau, sigma=sigma,
            price=bs_price(S, K, sigma, tau, r, is_call),
            delta=bs_delta(S, K, sigma, tau, r, is_call),
            gamma=bs_gamma(S, K, sigma, tau, r),
            vega=bs_vega(S, K, sigma, tau, r) / 100.0,
        )
