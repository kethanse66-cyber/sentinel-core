"""
Sec 2.1 — Baseline Avellaneda-Stoikov / GLFT reservation price, scalar inventory.
R(s, q, t) = s - q * gamma * sigma^2 * (T - t)

s      : mid price of underlying
q      : signed net inventory (units of underlying-equivalent)
gamma  : dealer risk aversion
sigma  : underlying volatility (annualized)
T - t  : time remaining (years)
"""
from __future__ import annotations


def reservation_price(s: float, q: float, gamma: float, sigma: float, tau: float) -> float:
    return s - q * gamma * (sigma ** 2) * tau
