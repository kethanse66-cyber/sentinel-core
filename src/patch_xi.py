p = "calibrate_lambdas.py"
s = open(p, encoding="utf-8").read()
old = '''iv_daily = a.groupby(a["timestamp"].dt.date)["iv"].last() / 100
xi = iv_daily.diff().dropna().std() * np.sqrt(252)'''
new = '''tm = a["timestamp"].dt.time
mid = a[(tm >= pd.Timestamp("10:30").time()) & (tm <= pd.Timestamp("14:30").time())
        & (a["timestamp"].dt.dayofweek != 1)]                                   # skip Tuesday expiries
iv_daily = mid.groupby(mid["timestamp"].dt.date)["iv"].median() / 100
dif = iv_daily.diff().dropna()
xi_std = dif.std() * np.sqrt(252)
xi = 1.4826 * (dif - dif.median()).abs().median() * np.sqrt(252)              # robust (MAD)
print(f"   ATM IV daily median range {iv_daily.min():.3f}-{iv_daily.max():.3f}; xi std-based {xi_std:.4f}, robust {xi:.4f}")'''
assert old in s
s = s.replace(old, new)
s = s.replace('print(f"9 lambda_delta', '''for th in (tau_h_secs, 30.0):
    Pt = RiskParams(gamma_ra, th / TRADING_SECONDS_YEAR, sigma_u, xi, lot_live)
    l = lambdas(S, Pt)
    print(f"   tau_h={th:5.1f}s -> lambda_d {l[0]:.3e}  lambda_g {l[1]:.3e}  lambda_v {l[2]:.3e}")
print(f"9 lambda_delta''')
open(p, "w", encoding="utf-8").write(s)
print("patched")
