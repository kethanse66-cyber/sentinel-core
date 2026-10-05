"""Sec 2.2 derivation checks: GLFT limit, marginal P&L, sign, expiry, IV shock."""
import numpy as np
from greeks_glft import Option, RiskParams, reservation, penalty, lambdas

S = 24800.0
P = RiskParams(gamma_ra=1e-5, tau_h=1/(252*6.25*4), sigma_u=0.13, xi=0.60, lot=75)
atm = Option(K=24800, tau=5/252, sigma=0.13, call=True)
ok = lambda c: "PASS" if c else "FAIL"
print("lam_d, lam_g, lam_v =", ["%.3e" % x for x in lambdas(S, P)])

q = 3 * 75
glft = q * P.gamma_ra * (P.sigma_u * S) ** 2 * P.tau_h
mine = lambdas(S, P)[0] * q
print(f"1 GLFT limit      {mine:.6f} vs {glft:.6f}  {ok(np.isclose(mine, glft))}")

book = [(Option(24900, 5/252, 0.13, True), -4), (Option(24700, 5/252, 0.135, False), 2)]
R, fair, parts = reservation(S, atm, book, P)
eps = 1e-4
fd = (penalty(S, book + [(atm, eps)], P) - penalty(S, book, P)) / eps
print(f"2 marginal P&L    linear {fair-R:.4f}  finite-diff {fd:.4f}  {ok(np.isclose(fair-R, fd, rtol=1e-3))}")

R2, f2, p2 = reservation(S, atm, [(atm, 5)], P)
print(f"3 sign (long G)   gamma-term {p2['gamma']:+.3f}  {ok(p2['gamma'] > 0 and R2 < f2)}")

for days in (5, 1, 0.25, 0.02):
    o = Option(24800, days/252, 0.13, True)
    Pc = RiskParams(P.gamma_ra, min(P.tau_h, o.tau), P.sigma_u, P.xi, P.lot)
    R3, f3, p3 = reservation(S, o, [(o, 5)], Pc)
    print(f"4 expiry {days:>5} d   fair {f3:9.1f}  gamma-shift {p3['gamma']:9.3f}  total-shift {f3-R3:9.3f}")

for dv in (0.0, 0.05):
    bk = [(Option(o.K, o.tau, o.sigma + dv, o.call), n) for o, n in book]
    a = Option(atm.K, atm.tau, atm.sigma + dv, True)
    R4, f4, p4 = reservation(S, a, bk, P)
    print(f"5 IV +{dv*100:.0f}pts   fair {f4:8.2f}  vega {p4['vega']:+.4f}  delta {p4['delta']:+.4f}  gamma {p4['gamma']:+.4f}")
