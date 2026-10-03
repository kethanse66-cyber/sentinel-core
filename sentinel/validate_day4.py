"""
Oct 4 sanity run: full R_i(s,t) wired end-to-end with a representative
portfolio state and starting lambdas. Full derivation checks (units,
marginal P&L, expiry, IV-shock) are Oct 5's task -- this just proves the
pipeline runs and the output is directionally sane.
"""
from sentinel.greeks import OptionGreeks
from sentinel.risk_engine import PortfolioGreeks, starting_lambdas, reservation_price_i

S = 25000.0          # NIFTY spot, illustrative
sigma_s = 0.12        # 12% annualized realized vol, illustrative
sigma_vov = 0.35      # vol-of-vol, illustrative starting seed
risk_aversion = 0.1   # dealer gamma, illustrative starting seed
tau = 5 / 365          # ~weekly expiry

coeffs = starting_lambdas(risk_aversion, sigma_s, S, sigma_vov, tau)
print("Starting coefficients:", coeffs)

atm_call = OptionGreeks.compute("NIFTY25000CE", S, K=25000, sigma=0.13, tau=tau, is_call=True)
print("ATM call Greeks:", atm_call)

# Book currently long delta, long gamma, short vega (illustrative)
book = PortfolioGreeks(delta_t=500.0, gamma_t=20.0, vega_t=-300.0)

bs_only = atm_call.price
r_i = reservation_price_i(S, atm_call, book, coeffs)
delta_term = coeffs.lambda_delta * book.delta_t * atm_call.delta
gamma_term = coeffs.lambda_gamma * book.gamma_t * atm_call.gamma
vega_term = coeffs.lambda_vega * book.vega_t * atm_call.vega

print(f"\nBS price:        {bs_only:.4f}")
print(f"  delta term:    -{delta_term:.4f}")
print(f"  gamma term:    +{gamma_term:.4f}")
print(f"  vega term:     +{vega_term:.4f}")
print(f"Greeks-aware R_i: {r_i:.4f}")
print(f"Adjustment:       {r_i - bs_only:+.4f}")

# KNOWN ISSUE, flagged for Oct 5 unit-consistency pass (not fixed today --
# today's scope is "implement + pick starting lambdas", not derive them
# rigorously): lambda_Gamma's S^2 scaling makes the gamma term dominate
# the delta term by ~2 orders of magnitude for realistic portfolio states
# (129 vs 0.005 here). Either lambda_Gamma's formula needs a rescale
# (divide by S somewhere, or express Gamma_t/gamma_i in notional terms
# rather than raw BS units) or the relative weighting is intentional and
# needs a justification -- decide tomorrow, not here.
print("\n[Oct 5 TODO] gamma term currently dominates delta term by ~2 orders"
      " of magnitude -- revisit lambda_Gamma scaling in the unit-consistency pass.")
