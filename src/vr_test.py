"""Gamma project - step 0: is NIFTY's intraday mean reversion real? (variance ratio test, 1 year of Dhan minutes)

The whole gamma project rests on one observation from vrp_test.py: measured with 15-minute returns NIFTY moved
more (RV 12.0) than measured once a day (9.9). If that is just noise, the project has no motivation. Test it first.

Variance ratio  VR = mean over days of (day's return)^2 / mean over days of (sum of the day's squared m-min returns)
  VR = 1  : moves add up like a random walk
  VR < 1  : moves inside the day partly reverse (mean reversion)    VR > 1 : moves continue (trend)
Ratio of MEANS (not mean of daily ratios), so a day with a near-zero return cannot blow it up. Numerator and
denominator are reported separately.
Uncertainty: day-block bootstrap (resample whole days, 9,999 times) -> 95% interval and p-value for VR = 1. Resampling
days keeps fat tails and the bars inside a day together, so no normality or homoskedasticity is assumed.
Versions (fixed before running):
  A open-to-close 09:15-15:30, 15-min bars            <- PRIMARY
  B skip the first 15 minutes (09:30-15:30)            does the open drive it?
  C 15:15 -> 15:15 next day incl. the overnight gap    the version vrp_test.py used
  D, E bar size 5 min / 30 min                         sensitivity
Also: first-order autocorrelation of 15-min returns inside the day (negative = reversal), day-clustered t.
Stability: first half vs second half of the year.
Output: E:\\sentinel\\reports\\vr_test.csv
"""
import os
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, to_ist

DHAN = os.path.join(BASE, "dhan")
N_BOOT = 9999
MAX_GAP_MIN = 5                  # a day with any hole longer than this inside the window is dropped, never filled


def load_spot():
    f = os.path.join(DHAN, "nifty_ATM_call_1y.parquet")
    d = pd.read_parquet(f, columns=["timestamp", "spot"])
    d["ts"] = to_ist(d["timestamp"])
    d = d[d["spot"] > 0].drop_duplicates("ts").sort_values("ts").set_index("ts")["spot"]
    return d


DROPPED = []


def covered(s, t0, t1):
    """True if the minute series has no hole longer than MAX_GAP_MIN between t0 and t1 (incl. both ends)."""
    t = np.r_[t0.value, s.index.values.astype("datetime64[ns]").astype(np.int64), t1.value]
    return np.diff(t).max() <= MAX_GAP_MIN * 60e9


def day_bars(spot, start, end, m):
    """Per day: log returns of m-minute bars between start and end (bar prices = last minute at or before)."""
    out = {}
    for day, s in spot.groupby(spot.index.normalize()):
        t0, t1 = day + pd.Timedelta(start + ":00"), day + pd.Timedelta(end + ":00")
        s = s[(s.index >= t0) & (s.index <= t1)]
        if len(s) < 0.8 * (t1 - t0).total_seconds() / 60 or not covered(s, t0, t1):
            DROPPED.append(day.strftime("%Y-%m-%d"))
            continue                                               # half days / holes: dropped, not forward-filled
        grid = pd.date_range(t0, t1, freq=f"{m}min")
        p = s.reindex(s.index.union(grid)).ffill().reindex(grid).dropna()
        if len(p) < 3:
            continue
        out[day.strftime("%Y-%m-%d")] = np.diff(np.log(p.values))
    return out


def overnight_bars(spot, m, at="15:15"):
    """15:15 -> 15:15 next trading day: m-min bars, the overnight gap is one bar (as in vrp_test.py)."""
    days = sorted(spot.index.normalize().unique())
    out = {}
    for d0, d1 in zip(days[:-1], days[1:]):
        a, b = d0 + pd.Timedelta(at + ":00"), d1 + pd.Timedelta(at + ":00")
        s = spot[(spot.index >= a - pd.Timedelta("5min")) & (spot.index <= b)]
        if len(s) < 300:
            continue
        s0, s1 = s[s.index.normalize() == d0], s[s.index.normalize() == d1]
        if not covered(s0, a - pd.Timedelta("5min"), d0 + pd.Timedelta("15:30:00")) or \
           not covered(s1, d1 + pd.Timedelta("09:15:00"), b):
            DROPPED.append(d0.strftime("%Y-%m-%d") + " (overnight)")
            continue
        grid = pd.date_range(a, b, freq=f"{m}min")
        p = s.reindex(s.index.union(grid)).ffill().reindex(grid).dropna()
        dd = p.index.normalize()
        p = p[((dd == d0) | (dd == d1)) & (p.index.time >= pd.Timestamp("09:15").time())
              & (p.index.time <= pd.Timestamp("15:30").time())]       # only the two sessions (no weekend points)
        # audit: starts at day-0 15:15, ends at day-1 15:15, one overnight bar 15:30 -> 09:15, all next-day bars present
        assert p.index[0] == a and p.index[-1] == b and p.index.is_unique, (d0, d1)
        assert len(p) == 2 + 1 + int((b - (d1 + pd.Timedelta("09:15:00"))) / pd.Timedelta(f"{m}min")), (d0, d1, len(p))
        out[d0.strftime("%Y-%m-%d")] = np.diff(np.log(p.values))
    return out


def vr_stats(bars, rng):
    days = sorted(bars)
    num = np.array([bars[d].sum() ** 2 for d in days])            # day's return squared
    den = np.array([(bars[d] ** 2).sum() for d in days])          # sum of squared bar returns
    vr = num.mean() / den.mean()
    idx = rng.integers(0, len(days), size=(N_BOOT, len(days)))
    boot = num[idx].mean(1) / den[idx].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # shifted-bootstrap p for VR = 1: the bootstrap spread of VR around its estimate is used as the null spread
    # around 1 (equivalent to imposing the null by translation). The 95% interval is the primary result.
    p = (np.abs(boot - vr) >= abs(vr - 1)).mean()
    return {"days": len(days), "vr": vr, "ci_lo": lo, "ci_hi": hi, "p_vr_eq_1": max(p, 1 / N_BOOT),
            "mean_day_ret_sq_bp2": num.mean() * 1e8, "mean_rv_bp2": den.mean() * 1e8}


def autocorr(bars):
    """Lag-1 autocorrelation of bar returns inside each day; t-stat clustered by day."""
    x, y, g = [], [], []
    for i, d in enumerate(sorted(bars)):
        r = bars[d]
        if len(r) > 2:
            x.append(r[:-1]); y.append(r[1:]); g.append(np.full(len(r) - 1, i))
    x, y, g = np.concatenate(x), np.concatenate(y), np.concatenate(g)
    x = (x - x.mean()) / x.std(); y = (y - y.mean()) / y.std()
    rho = (x * y).mean()
    e = x * y - rho
    s = np.sqrt(sum(e[g == k].sum() ** 2 for k in np.unique(g))) / len(x)
    return rho, rho / s


def main():
    rng = np.random.default_rng(0)
    spot = load_spot()
    print(f"NIFTY spot minutes: {spot.index.min()} to {spot.index.max()} ({spot.index.normalize().nunique()} days)")
    versions = [("A open-close, 15 min (PRIMARY)", day_bars(spot, "09:15", "15:30", 15)),
                ("B skip first 15 min, 15 min", day_bars(spot, "09:30", "15:30", 15)),
                ("C 15:15->15:15 incl. overnight", overnight_bars(spot, 15)),
                ("D open-close, 5 min", day_bars(spot, "09:15", "15:30", 5)),
                ("E open-close, 30 min", day_bars(spot, "09:15", "15:30", 30))]
    rows = []
    print(f"\n{'version':32s} {'days':>5s} {'VR':>6s} {'95% interval':>15s} {'p shift':>8s} {'day ret^2':>10s} {'sum bar^2':>10s} {'autocorr':>9s} {'t':>6s}")
    for name, bars in versions:
        if len(bars) < 30:
            print(f"{name:32s} too few days"); continue
        s = vr_stats(bars, rng); rho, t = autocorr(bars)
        s.update({"version": name, "autocorr_lag1": rho, "autocorr_t": t}); rows.append(s)
        print(f"{name:32s} {s['days']:5d} {s['vr']:6.3f} [{s['ci_lo']:5.3f}, {s['ci_hi']:5.3f}] {s['p_vr_eq_1']:8.4f} "
              f"{s['mean_day_ret_sq_bp2']:10.0f} {s['mean_rv_bp2']:10.0f} {rho:+9.3f} {t:6.1f}")
    # stability of the primary version
    A = versions[0][1]
    days = sorted(A)
    for label, sel in [("A, first half of year", days[:len(days) // 2]), ("A, second half of year", days[len(days) // 2:])]:
        sub = {d: A[d] for d in sel}
        s = vr_stats(sub, rng); rho, t = autocorr(sub)
        s.update({"version": label, "autocorr_lag1": rho, "autocorr_t": t}); rows.append(s)
        print(f"{label:32s} {s['days']:5d} {s['vr']:6.3f} [{s['ci_lo']:5.3f}, {s['ci_hi']:5.3f}] {s['p_vr_eq_1']:8.4f} "
              f"{s['mean_day_ret_sq_bp2']:10.0f} {s['mean_rv_bp2']:10.0f} {rho:+9.3f} {t:6.1f}")
    print(f"\ndays dropped for holes > {MAX_GAP_MIN} min or half sessions (never forward-filled): {len(DROPPED)}"
          + (f" e.g. {', '.join(DROPPED[:5])}" if DROPPED else ""))
    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "vr_test.csv"), index=False)
    print("\nPRIMARY = version A and its 95% interval (decided before running). Whole interval below 1 = intraday moves")
    print("reverse in this sample; interval containing 1 = not proven. Sensitivity rows never replace the primary result.")
    print("VR < 1 is consistent with dealer hedging but does not prove it - that is what the gamma test is for.")
    print("day ret^2 and sum bar^2 in basis points squared (numerator and denominator of VR).")
    print("Saved", os.path.join(REPORTS, "vr_test.csv"))


if __name__ == "__main__":
    main()
