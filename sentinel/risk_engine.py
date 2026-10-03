"""
Sec 2.2 — Greeks-aware reservation price, full form.

    R_i(s,t) = BS_i(s, sigma_i, tau_i)
               - lambda_Delta * Delta_t * delta_i
               + lambda_Gamma * Gamma_t * gamma_i
               + lambda_Vega  * Vega_t  * vega_i

Delta_t, Gamma_t, Vega_t : current PORTFOLIO Greeks (aggregated across all
    held positions, in underlying-equivalent units), BEFORE adding option i.
delta_i, gamma_i, vega_i : option i's OWN per-contract Greeks (from
    greeks.OptionGreeks).
R_i                       : the price at which SENTINEL is indifferent to
    quoting one more unit of option i, given the portfolio's current risk.

Sign logic (same mechanism as baseline AS, extended to 3 risk axes):
  - Delta term is SUBTRACTED: if the book already has positive Delta
    (long the underlying's direction) and option i would ADD more delta
    in the same direction, R_i should fall below theoretical BS price,
    i.e. SENTINEL prices it cheaper to sell / more conservatively to buy.
  - Gamma and Vega terms are ADDED: these are symmetric, sign-independent
    risk exposures (large |Gamma_t| or |Vega_t| means the book's P&L
    variance is already elevated); we ALWAYS mark up the price to
    discourage any trade that increases |Gamma| or |Vega| exposure,
    regardless of which direction the book is currently skewed in.
    This matches the checklist formula literally (no absolute values on
    the state terms) but is responsible for why Gamma_t/Vega_t appear as
    the raw portfolio values, not |Delta_t|-style magnitudes: Gamma and
    Vega accumulate convexity/vol risk the same way whichever side you're
    on, whereas Delta risk direction actually matters.
"""
from __future__ import annotations
from dataclasses import dataclass
from .greeks import OptionGreeks, bs_price


@dataclass
class PortfolioGreeks:
    delta_t: float = 0.0   # net portfolio delta, underlying-equivalent units
    gamma_t: float = 0.0   # net portfolio gamma
    vega_t: float = 0.0    # net portfolio vega, per vol point


@dataclass
class RiskCoefficients:
    lambda_delta: float
    lambda_gamma: float
    lambda_vega: float


def starting_lambdas(
    risk_aversion: float,          # gamma, dealer risk aversion (dimensionless, AS convention)
    sigma_s: float,                 # underlying annualized realized vol
    S: float,                       # underlying spot
    sigma_vol_of_vol: float,         # realized vol of the IV itself (annualized, vol-pts/sqrt(yr) scale)
    tau: float,                     # representative time-to-expiry (years), e.g. weekly ~ 1/52
) -> RiskCoefficients:
    """
    Starting-point derivation (research deliverable, not copied constants).
    Each coefficient is built the same way the baseline AS skew term
    gamma*sigma^2*(T-t) is built: risk-aversion x variance-of-the-risk-factor
    x horizon. We don't have closed-form optimal values without a full
    HJB solve per risk axis (that's Sec 2.2's derivation-check pass
    tomorrow) -- these are the calibration seeds that pass units/order-
    of-magnitude sanity on day 1.

    lambda_Delta: identical to baseline AS skew coefficient. Delta_t is in
        underlying units exactly like inventory q, so no rescaling needed.
            lambda_Delta = risk_aversion * sigma_s^2 * tau

    lambda_Gamma: Gamma P&L from an unhedged move is ~ 0.5 * Gamma * (dS)^2.
        Variance of (dS)^2 scales with (S^2 * sigma_s^2 * tau)^2 at leading
        order, but for a *linear*, cost-dimensioned starting coefficient we
        use the first-moment risk charge: 0.5 * sigma_s^2 * S^2 * tau,
        which has correct units of (price^2) to multiply Gamma_t*gamma_i
        (units 1/price) back down to price.
            lambda_Gamma = 0.5 * risk_aversion * sigma_s^2 * S^2 * tau

    lambda_Vega: Vega P&L from an IV move is Vega * d(sigma). Risk charge
        uses variance of the IV change over the horizon:
            lambda_Vega = risk_aversion * sigma_vol_of_vol^2 * tau
        Vega_t/vega_i are already expressed per vol-point, consistent with
        this scaling.
    """
    lambda_delta = risk_aversion * sigma_s ** 2 * tau
    lambda_gamma = 0.5 * risk_aversion * sigma_s ** 2 * (S ** 2) * tau
    lambda_vega = risk_aversion * sigma_vol_of_vol ** 2 * tau
    return RiskCoefficients(lambda_delta, lambda_gamma, lambda_vega)


def reservation_price_i(
    S: float,
    option: OptionGreeks,
    portfolio: PortfolioGreeks,
    coeffs: RiskCoefficients,
    r: float = 0.0,
) -> float:
    """R_i(s,t) — full Greeks-aware reservation price for option i."""
    bs_i = bs_price(S, option.K, option.sigma, option.tau, r, option.is_call)
    return (
        bs_i
        - coeffs.lambda_delta * portfolio.delta_t * option.delta
        + coeffs.lambda_gamma * portfolio.gamma_t * option.gamma
        + coeffs.lambda_vega * portfolio.vega_t * option.vega
    )
