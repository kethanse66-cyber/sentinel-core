"""Calibrate Greeks-aware GLFT parameters (Sec 2.2) from real data. Writes config/greeks_glft.json."""
import json, glob, os
import numpy as np, pandas as pd, pyarrow.dataset as ds
from greeks import black_scholes_greeks
from greeks_glft import bs, RiskParams, lambdas

DHAN = r"C:\quant-data\sentinel\dhan"
CLEAN = r"C:\quant-data\sentinel\clean"
OUT = os.path.join(os.path.dirname(__file__), "..", "config", "greeks_glft.json")
TRADING_SECONDS_YEAR = 252 * 6.25 * 3600

# ---------- 1. Dhan ATM call: underlying vol and vol-of-vol ----------
a = pd.read_parquet(os.path.join(DHAN, "nifty_ATM_call_1y.parquet")).sort_values("timestamp")
a = a[a["iv"] > 0].drop_duplicates("timestamp")
spot = a.set_index("timestamp")["spot"]
r1 = np.log(spot).diff().dropna()
r1 = r1[r1.index.normalize() == r1.index.to_series().shift(1).dt.normalize()]      # drop overnight gaps
sigma_u = r1.std() * np.sqrt(252 * 375)
tm = a["timestamp"].dt.time
mid = a[(tm >= pd.Timestamp("10:30").time()) & (tm <= pd.Timestamp("14:30").time())
        & (a["timestamp"].dt.dayofweek != 1)]                                   # skip Tuesday expiries
iv_daily = mid.groupby(mid["timestamp"].dt.date)["iv"].median() / 100
dif = iv_daily.diff().dropna()
xi_std = dif.std() * np.sqrt(252)
xi = 1.4826 * (dif - dif.median()).abs().median() * np.sqrt(252)              # robust (MAD)
print(f"   ATM IV daily median range {iv_daily.min():.3f}-{iv_daily.max():.3f}; xi std-based {xi_std:.4f}, robust {xi:.4f}")
print(f"1 sigma_u (realised, 1-min, intraday) = {sigma_u:.4f}   [{len(r1):,} returns]")
print(f"2 xi (vol of ATM IV, daily)            = {xi:.4f}   [{len(iv_daily)} days]")

# ---------- 2. Cross-check: my BS Greeks vs your validated greeks.py ----------
row = a.iloc[len(a) // 2]
t = 5 / 365
mine = bs(row["spot"], row["strike"], t, row["iv"] / 100, r=0.065, call=True)
yours = black_scholes_greeks(row["spot"], row["strike"], t, row["iv"] / 100, r=0.065, option_type="call")
same = np.allclose([mine[1], mine[2], mine[3] / 100], [yours["delta"], yours["gamma"], yours["vega"]], rtol=1e-9)
print(f"3 greeks match your engine (vega/100)  = {'PASS' if same else 'FAIL'}")

# ---------- 3. MBP-5: half-spread, queue size, traded volume rate (all clean days) ----------
cols = ["instrument_token", "exchange_timestamp", "bid_price_1", "ask_price_1", "bid_qty_1",
        "ask_qty_1", "volume_traded", "last_traded_quantity"]
rows = []
for day in sorted(glob.glob(os.path.join(CLEAN, "date=*"))):
    d = ds.dataset(day, format="parquet").to_table(columns=cols).to_pandas()
    d = d[(d.bid_price_1 > 0) & (d.ask_price_1 > d.bid_price_1)]
    d["mid"] = (d.bid_price_1 + d.ask_price_1) / 2
    d = d[(d.mid > 80) & (d.mid < 300)]                                    # near-ATM weekly options
    g = d.groupby("instrument_token")
    per = pd.DataFrame({
        "half_spread": g.apply(lambda x: ((x.ask_price_1 - x.bid_price_1) / 2).median()),
        "queue": g.apply(lambda x: ((x.bid_qty_1 + x.ask_qty_1) / 2).median()),
        "vol": g.volume_traded.max() - g.volume_traded.min(),
        "secs": (g.exchange_timestamp.max() - g.exchange_timestamp.min()).dt.total_seconds(),
        "lot": g.last_traded_quantity.agg(lambda s: s[s > 0].min() if (s > 0).any() else np.nan),
    })
    per = per[(per.secs > 3600) & (per.vol > 0)]
    per["day"] = os.path.basename(day)
    rows.append(per)
m = pd.concat(rows)
m["fill_secs"] = m["queue"] / (m["vol"] / m["secs"] / 2)                 # queue ahead / one-side flow
half_spread = m["half_spread"].median()
tau_h_secs = m["fill_secs"].median()
lot_live = int(m["lot"].mode().iloc[0])
print(f"4 near-ATM tokens x days               = {len(m):,} across {m.day.nunique()} days")
print(f"5 median half-spread                   = Rs {half_spread:.3f} per unit")
print(f"6 median time to fill at touch (tau_h) = {tau_h_secs:.1f} s")
print(f"7 live lot size (min trade qty)        = {lot_live}")

# ---------- 4. Risk aversion: 1 lot of ATM delta shifts quote by 1/4 half-spread ----------
S = float(spot.iloc[-1])
tau_h = tau_h_secs / TRADING_SECONDS_YEAR
d_lot = 0.5 * lot_live
target_per_unit = 0.25 * half_spread
gamma_ra = target_per_unit * lot_live / ((sigma_u * S) ** 2 * tau_h * d_lot ** 2)
P = RiskParams(gamma_ra=gamma_ra, tau_h=tau_h, sigma_u=sigma_u, xi=xi, lot=lot_live)
lam = lambdas(S, P)
print(f"8 gamma_ra                             = {gamma_ra:.3e} per Rs")
for th in (tau_h_secs, 30.0):
    Pt = RiskParams(gamma_ra, th / TRADING_SECONDS_YEAR, sigma_u, xi, lot_live)
    l = lambdas(S, Pt)
    print(f"   tau_h={th:5.1f}s -> lambda_d {l[0]:.3e}  lambda_g {l[1]:.3e}  lambda_v {l[2]:.3e}")
print(f"9 lambda_delta, lambda_gamma, lambda_vega = {lam[0]:.3e}, {lam[1]:.3e}, {lam[2]:.3e}")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(dict(gamma_ra=gamma_ra, tau_h_years=tau_h, tau_h_seconds=tau_h_secs, sigma_u=sigma_u, xi=xi,
               lot=lot_live, half_spread=half_spread, ref_spot=S, lambdas=dict(delta=lam[0], gamma=lam[1], vega=lam[2]),
               source=dict(dhan_days=int(len(iv_daily)), clean_days=int(m.day.nunique()))), open(OUT, "w"), indent=2)
print(f"\nsaved -> {os.path.abspath(OUT)}")
