"""Sec 2.2 derivation checks on CALIBRATED parameters (config/greeks_glft.json)."""
import json, os, numpy as np
from greeks_glft import Option, RiskParams, reservation, penalty, lambdas

c = json.load(open(os.path.join(os.path.dirname(__file__), "..", "config", "greeks_glft.json")))
S = c["ref_spot"]; lot = c["lot"]; hs = c["half_spread"]
P = RiskParams(c["gamma_ra"], c["tau_h_years"], c["sigma_u"], c["xi"], lot)
K = round(S / 50) * 50
atm = Option(K, 5/252, 0.13, True)
ok = lambda b: "PASS" if b else "FAIL"
print(f"spot {S:.1f}  ATM {K}  lot {lot}  half-spread Rs {hs:.2f}  xi {c['xi']:.3f}")

q = 3 * lot
l = lambdas(S, P)
glft = q * P.gamma_ra * (P.sigma_u * S) ** 2 * P.tau_h
print(f"1 GLFT limit       {l[0]*q:.6f} vs {glft:.6f}  {ok(np.isclose(l[0]*q, glft))}")

book = [(Option(K + 100, 5/252, 0.13, True), -4), (Option(K - 100, 5/252, 0.135, False), 2)]
R, f, parts = reservation(S, atm, book, P)
eps = 1e-4
fd = (penalty(S, book + [(atm, eps)], P) - penalty(S, book, P)) / eps
print(f"2 marginal P&L     {f-R:.5f} vs {fd:.5f}  {ok(np.isclose(f-R, fd, rtol=1e-3))}")

R2, f2, p2 = reservation(S, atm, [(atm, 1)], P)
print(f"3 sign (long 1 lot) shift {f2-R2:+.4f} Rs/lot  {ok(R2 < f2)}")
per_unit = p2["delta"] / lot; print(f"   split per unit: delta {p2['delta']/lot:.4f}  vega {p2['vega']/lot:.4f}  gamma {p2['gamma']/lot:.4f}")
print(f"4 1-lot delta term {per_unit:.4f} Rs/unit = {per_unit/hs:.2f} x half-spread (target 0.25)  {ok(abs(per_unit/hs-0.25)<0.05)}")

for days in (5, 1, 0.25, 0.02):
    o = Option(K, days/252, 0.13, True)
    Pc = RiskParams(P.gamma_ra, min(P.tau_h, o.tau), P.sigma_u, P.xi, lot)
    R3, f3, p3 = reservation(S, o, [(o, 1)], Pc)
    print(f"5 expiry {days:>5} d  shift/unit {(f3-R3)/lot:.4f} Rs = {(f3-R3)/lot/hs:.2f} x half-spread  (gamma part {p3['gamma']/lot:.4f})")

