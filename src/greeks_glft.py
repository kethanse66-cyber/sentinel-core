"""
greeks_glft.py - Greeks-aware GLFT reservation pricing (SENTINEL spec Sec 2.2).

Penalty on portfolio risk (rupees):  U = 1/2*lam_d*D^2 + 1/2*lam_g*G^2 + 1/2*lam_v*V^2
Marginal cost of one lot of option i: lam_d*D*d_i + lam_g*G*g_i + lam_v*V*v_i
Reservation price: R_i = BS_i - lam_d*D*d_i - lam_g*G*g_i - lam_v*V*v_i   (all terms subtracted;
spec v5 writes +lam_g and +lam_v, which rewards adding risk already held)

Lambdas from ONE risk aversion gamma (1/Rs) and holding horizon tau_h (years):
    lam_d = gamma * (sigma*S)^2 * tau_h          -> reduces to GLFT q*gamma*sigma^2*(T-t)
    lam_g = gamma * 0.5 * (sigma*S)^4 * tau_h^2   variance of 1/2*G*dS^2
    lam_v = gamma * xi^2 * tau_h                  xi = vol of implied vol
"""
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm


def bs(S, K, tau, sigma, r=0.0, call=True):
    """Price, delta, gamma, vega per 1 unit of underlying. Vega per 1.00 of sigma."""
    tau = np.maximum(tau, 1e-10)
    sq = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * tau) / sq
    d2 = d1 - sq
    if call:
        price = S * norm.cdf(d1) - K * np.exp(-r * tau) * norm.cdf(d2)
        delta = norm.cdf(d1)
    else:
        price = K * np.exp(-r * tau) * norm.cdf(-d2) - S * norm.cdf(-d1)
        delta = norm.cdf(d1) - 1.0
    gamma = norm.pdf(d1) / (S * sq)
    vega = S * norm.pdf(d1) * np.sqrt(tau)
    return price, delta, gamma, vega


@dataclass
class Option:
    K: float
    tau: float
    sigma: float
    call: bool = True


@dataclass
class RiskParams:
    gamma_ra: float
    tau_h: float
    sigma_u: float
    xi: float
    lot: int = 75


def lambdas(S, p):
    sS2 = (p.sigma_u * S) ** 2
    return (p.gamma_ra * sS2 * p.tau_h,
            p.gamma_ra * 0.5 * sS2**2 * p.tau_h**2,
            p.gamma_ra * p.xi**2 * p.tau_h)


def lot_greeks(S, opt, lot, r=0.0):
    price, d, g, v = bs(S, opt.K, opt.tau, opt.sigma, r, opt.call)
    return price * lot, d * lot, g * lot, v * lot


def portfolio_greeks(S, book, lot, r=0.0):
    D = G = V = 0.0
    for opt, n in book:
        _, d, g, v = lot_greeks(S, opt, lot, r)
        D += n * d; G += n * g; V += n * v
    return D, G, V


def reservation(S, opt, book, p, r=0.0, hedge_delta=0.0):
    lam_d, lam_g, lam_v = lambdas(S, p)
    D, G, V = portfolio_greeks(S, book, p.lot, r)
    D += hedge_delta
    fair, d_i, g_i, v_i = lot_greeks(S, opt, p.lot, r)
    parts = dict(delta=lam_d * D * d_i, gamma=lam_g * G * g_i, vega=lam_v * V * v_i)
    return fair - sum(parts.values()), fair, parts


def penalty(S, book, p, r=0.0, hedge_delta=0.0):
    lam_d, lam_g, lam_v = lambdas(S, p)
    D, G, V = portfolio_greeks(S, book, p.lot, r)
    D += hedge_delta
    return 0.5 * (lam_d * D**2 + lam_g * G**2 + lam_v * V**2)
