"""SENTINEL Sec 2.5 - SVI implied-volatility surface with no-arbitrage checks.

For every 1-minute snapshot and expiry (input: build_iv.py output):
  1. Fit raw SVI to total variance w(k) = a + b(rho(k-m) + sqrt((k-m)^2 + s^2)), k = ln(K/F),
     on fresh OTM mid IVs. Residuals are in units of the half bid-ask spread in vol, so |r| <= 1
     means the fit sits inside the market; soft-L1 loss keeps one bad quote from bending the smile.
     Hard constraints: b >= 0, |rho| < 1, s > 0, min variance a + b s sqrt(1-rho^2) >= 0,
     Roger Lee wing bound b(1 + |rho|) <= 2.
  2. Butterfly check: Gatheral's density g(k) >= 0 on a grid over the quoted range.
     If violated, refit with g violations added as penalty residuals.
  3. Calendar check: total variance non-decreasing in T at every k (only when >= 2 expiries are quoted).
  4. Fallback when strikes are thin (< 5 points), the fit fails, or arbitrage survives the penalty:
     reuse the last good fit for that expiry (<= 15 min old) with only the level `a` re-fitted.
     Otherwise the snapshot is marked no_fit; nothing is silently invented.

Output: C:\\quant-data\\sentinel\\iv_surface\\<inst>\\date=YYYY-MM-DD\\svi.parquet
        E:\\sentinel\\reports\\iv_surface_diagnostics.csv, iv_smiles_<inst>.png

Usage:  python iv_surface.py            # fit missing days
        python iv_surface.py --force    # refit everything
"""
import glob, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

BASE = r"C:\quant-data\sentinel"
REPORTS = r"E:\sentinel\reports"
INSTS = ["nifty", "banknifty"]
MIN_POINTS = 5
MIN_MID = 0.10             # Rs; below two ticks the price is mostly rounding
HS_FLOOR = 0.0002          # 0.02 vol pts: floor on the half-spread used as residual scale (NIFTY ATM spreads are ~0.03 vol pts)
MAX_RMSE = 2.0             # vol pts: worse than this counts as a failed fit
FALLBACK_MAX_AGE = pd.Timedelta(minutes=15)
CAL_TOL = 0.05             # vol pts: calendar shortfall smaller than this is inside quote noise
G_TOL = -1e-6
FIT_EVERY_MIN = 5          # fit the surface every 5 minutes (params are smooth; downstream interpolates)
PNAMES = ["a", "b", "rho", "m", "s"]


# ----------------------------------------------------------------------------- SVI algebra
def svi_w(p, k):
    a, b, rho, m, s = p
    x = k - m
    return a + b * (rho * x + np.sqrt(x * x + s * s))


def svi_iv(p, k, T):
    return np.sqrt(np.maximum(svi_w(p, k), 0.0) / T)


def svi_g(p, k):
    """Gatheral butterfly density; >= 0 everywhere means no butterfly arbitrage."""
    a, b, rho, m, s = p
    x = k - m
    r = np.sqrt(x * x + s * s)
    w = a + b * (rho * x + r)
    w1 = b * (rho + x / r)
    w2 = b * s * s / r ** 3
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1 - k * w1 / (2 * w)) ** 2 - (w1 ** 2 / 4) * (1 / w + 0.25) + w2 / 2
    return np.where(w > 0, g, -np.inf)


# ----------------------------------------------------------------------------- fitting
def _residuals(p, k, iv, hs, T, wscale, kg, lam_g):
    a, b, rho, m, s = p
    w = svi_w(p, k)
    fit = np.sqrt(np.maximum(w, 1e-14) / T)
    r = (fit - iv) / hs
    pen = [50.0 * max(0.0, -(a + b * s * np.sqrt(1 - rho * rho))) / wscale,      # min variance >= 0
           50.0 * max(0.0, b * (1 + abs(rho)) - 2.0)]                            # Lee wing bound
    if lam_g:
        pen.extend(lam_g * np.maximum(0.0, -svi_g(p, kg)))
    return np.concatenate([r, pen])


def _bounds(k, w):
    span = max(k.max() - k.min(), 0.01)
    lo = [-2 * w.max(), 0.0, -0.999, k.min() - span, 1e-4]
    hi = [2 * w.max(), 2.0, 0.999, k.max() + span, 2.0]
    return lo, hi


def _starts(k, w, prev):
    if prev is not None:
        return [np.asarray(prev, float)]
    wmin, kmin = w.min(), k[np.argmin(w)]
    span = max(k.max() - k.min(), 0.01)
    slope = max((w.max() - wmin) / span, 1e-6)
    out = []
    for rho in (-0.5, 0.0, 0.4):
        for s in (0.1 * span, 0.5 * span):
            b = slope
            out.append(np.array([wmin - b * s * np.sqrt(1 - rho ** 2), b, rho, kmin, s]))
    return out


def fit_svi(k, iv, hs, T, prev=None):
    """Return (params, info) or (None, info)."""
    w = iv * iv * T
    lo, hi = _bounds(k, w)
    wscale = max(w.mean(), 1e-12)
    pad = 0.05 * max(k.max() - k.min(), 0.01)
    kg = np.linspace(k.min() - pad, k.max() + pad, 81)
    best = None
    for x0 in _starts(k, w, prev):
        x0 = np.clip(x0, np.array(lo) + 1e-12, np.array(hi) - 1e-12)
        try:
            r = least_squares(_residuals, x0, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, x_scale="jac",
                              args=(k, iv, hs, T, wscale, kg, 0.0), max_nfev=400)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        return None, {"penalized": False}
    p = best.x
    penalized = False
    if np.min(svi_g(p, kg)) < G_TOL:
        penalized = True
        lam = 100.0 * np.sqrt(len(k))
        r = least_squares(_residuals, p, bounds=(lo, hi), loss="soft_l1", f_scale=1.0, x_scale="jac",
                          args=(k, iv, hs, T, wscale, kg, lam), max_nfev=800)
        p = r.x
    return p, {"penalized": penalized}


def refit_level(prev, k, iv, hs, T):
    """Fallback: keep the shape of the last good fit, move only the level a."""
    p0 = np.asarray(prev, float).copy()

    def res(x):
        p = p0.copy(); p[0] = x[0]
        return (svi_iv(p, k, T) - iv) / hs
    r = least_squares(res, [p0[0]], loss="soft_l1")
    p0[0] = r.x[0]
    return p0


def diagnostics(p, k, iv, ivb, iva, T):
    fit = svi_iv(p, k, T)
    err = (fit - iv) * 100
    lo = np.where(np.isfinite(ivb), ivb, 0.0)
    within = ((fit >= lo - 1e-9) & (fit <= iva + 1e-9)).mean() * 100
    pad = 0.05 * max(k.max() - k.min(), 0.01)
    g = svi_g(p, np.linspace(k.min() - pad, k.max() + pad, 201))
    a, b, rho, m, s = p
    x = -m
    r = np.sqrt(x * x + s * s)
    w0 = svi_w(p, 0.0)
    w1 = b * (rho + x / r)
    return {"rmse_volpts": float(np.sqrt(np.mean(err ** 2))), "max_err_volpts": float(np.abs(err).max()),
            "within_spread_pct": float(within), "min_g": float(np.min(g)),
            "atm_iv": float(np.sqrt(max(w0, 0) / T)),
            "atm_skew": float(w1 / (2 * np.sqrt(max(w0, 1e-14) * T)))}        # d sigma / dk at k = 0


def fit_day(df):
    pts = df[df["fresh"] & df["otm"] & (df["st_mid"] == 0) & (df["mid"] >= MIN_MID) & (df["T"] > 0)].copy()
    pts = pts[pts["ts"].dt.minute % FIT_EVERY_MIN == 0]
    hs = np.where(pts["iv_bid"].notna(), 0.5 * (pts["iv_ask"] - pts["iv_bid"]), pts["iv_ask"] - pts["iv_mid"])
    pts["hs"] = np.clip(np.nan_to_num(hs, nan=0.02), HS_FLOOR, None)
    rows, last_good = [], {}
    for (ts, exp), g in pts.groupby(["ts", "expiry_dt"], sort=True):
        g = g.sort_values("k")
        k, iv, hsv = g["k"].values, g["iv_mid"].values, g["hs"].values
        ivb, iva = g["iv_bid"].values, g["iv_ask"].values
        T, F = float(g["T"].iloc[0]), float(g["F"].iloc[0])
        row = {"ts": ts, "expiry_dt": exp, "T": T, "F": F, "n_points": len(g), "k_min": k.min(), "k_max": k.max()}
        prev = last_good.get(exp)
        prev_ok = prev is not None and ts - prev[0] <= FALLBACK_MAX_AGE
        p, status = None, "no_fit"
        if len(g) >= MIN_POINTS:
            p, info = fit_svi(k, iv, hsv, T, prev[1] if prev_ok else None)
            if p is None and prev_ok:
                p, info = fit_svi(k, iv, hsv, T, None)
            if p is not None:
                d = diagnostics(p, k, iv, ivb, iva, T)
                if d["min_g"] >= G_TOL and d["rmse_volpts"] <= MAX_RMSE:
                    status = "svi_penalized" if info["penalized"] else "svi"
                else:
                    p = None
        if p is None and prev_ok and len(g) >= 1:
            q = refit_level(prev[1], k, iv, hsv, T)
            d = diagnostics(q, k, iv, ivb, iva, T)
            if d["min_g"] >= G_TOL:
                p, status = q, "fallback_prev"
        if p is not None:
            row.update(dict(zip(PNAMES, p)))
            row.update(diagnostics(p, k, iv, ivb, iva, T))
            if status in ("svi", "svi_penalized"):
                last_good[exp] = (ts, p)
        row["status"] = status
        rows.append(row)
    out = pd.DataFrame(rows)
    # expiry rank per snapshot: 1 = front, 2 = next
    out["expiry_rank"] = out.groupby("ts")["T"].rank(method="dense").astype(int) if len(out) else []
    # calendar check: total variance must not decrease with T at the same k.
    # Checked only on the k-range quoted by BOTH expiries (SVI wings outside the data are extrapolation),
    # with a tolerance of CAL_TOL vol points measured on the longer expiry.
    out["calendar_ok"] = np.nan
    out["calendar_worst_volpts"] = np.nan
    fitted = out[out["status"] != "no_fit"]
    for ts, g in fitted.groupby("ts"):
        if g["expiry_dt"].nunique() < 2:
            continue
        g = g.sort_values("T")
        worst = 0.0
        for (_, r1), (_, r2) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            lo, hi = max(r1["k_min"], r2["k_min"]), min(r1["k_max"], r2["k_max"])
            if hi <= lo:
                continue
            kg = np.linspace(lo, hi, 41)
            w1 = svi_w(r1[PNAMES].values.astype(float), kg)
            w2 = svi_w(r2[PNAMES].values.astype(float), kg)
            # shortfall of w2 below w1, expressed in vol points of the longer expiry
            short = np.sqrt(np.maximum(w1, 0) / r2["T"]) - np.sqrt(np.maximum(w2, 0) / r2["T"])
            worst = max(worst, float(short.max()) * 100)
        out.loc[g.index, "calendar_worst_volpts"] = worst
        out.loc[g.index, "calendar_ok"] = float(worst <= CAL_TOL)
    return out, pts


def plot_smiles(inst, examples):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping smile figure")
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharey=False)
    for ax, (title, pts, row) in zip(axes.ravel(), examples):
        lo = np.where(pts["iv_bid"].notna(), pts["iv_bid"], pts["iv_mid"]) * 100
        hi = pts["iv_ask"].values * 100
        mid = pts["iv_mid"].values * 100
        ax.errorbar(pts["k"], mid, yerr=[mid - lo, hi - mid], fmt="o", ms=3, color="#444", ecolor="#999",
                    capsize=2, label="market bid / mid / ask IV")
        if row is not None and row["status"] != "no_fit":
            kk = np.linspace(pts["k"].min() - 0.005, pts["k"].max() + 0.005, 200)
            ax.plot(kk, svi_iv(row[PNAMES].values.astype(float), kk, row["T"]) * 100, color="#1f5aa6", lw=1.8,
                    label=f"SVI ({row['status']}, RMSE {row['rmse_volpts']:.2f} vol pts)")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("log-moneyness k = ln(K/F)")
        ax.set_ylabel("implied vol (%)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper center")
    fig.suptitle(f"{inst.upper()} implied-volatility smiles: market quotes vs SVI fit", fontsize=12)
    fig.tight_layout()
    os.makedirs(REPORTS, exist_ok=True)
    path = os.path.join(REPORTS, f"iv_smiles_{inst}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saved", path)


def main(force=False):
    summary = []
    for inst in INSTS:
        days = sorted(glob.glob(os.path.join(BASE, "iv", inst, "date=*")))
        if not days:
            continue
        print(f"\n===== {inst.upper()} =====")
        examples = []
        for d in days:
            ds = d.split("date=")[-1]
            out_dir = os.path.join(BASE, "iv_surface", inst, f"date={ds}")
            out_path = os.path.join(out_dir, "svi.parquet")
            df = pd.read_parquet(os.path.join(d, "iv.parquet"))
            if os.path.exists(out_path) and not force:
                res = pd.read_parquet(out_path)
                pts = None
            else:
                print(f"{ds}  fitting...", end="\r", flush=True)
                res, pts = fit_day(df)
                os.makedirs(out_dir, exist_ok=True)
                res.to_parquet(out_path, index=False)
            st = res["status"].value_counts(normalize=True) * 100
            f = res[res["status"] != "no_fit"]
            cal = res.drop_duplicates("ts")["calendar_ok"].dropna()
            s = {"inst": inst, "date": ds, "fits": len(res),
                 "svi_%": round(st.get("svi", 0), 1), "penalized_%": round(st.get("svi_penalized", 0), 1),
                 "fallback_%": round(st.get("fallback_prev", 0), 1), "no_fit_%": round(st.get("no_fit", 0), 1),
                 "median_points": int(res["n_points"].median()),
                 "median_rmse_volpts": round(f["rmse_volpts"].median(), 3) if len(f) else np.nan,
                 "within_spread_%": round(f["within_spread_pct"].mean(), 1) if len(f) else np.nan,
                 "butterfly_violations": int((f["min_g"] < G_TOL).sum()) if len(f) else 0,
                 "calendar_checked": len(cal), "calendar_violations": int((cal == 0).sum()),
                 "calendar_worst_volpts": round(res["calendar_worst_volpts"].max(), 3) if len(cal) else np.nan,
                 "atm_iv_front_%": round(f.loc[f["expiry_rank"] == 1, "atm_iv"].median() * 100, 2) if len(f) else np.nan,
                 "atm_iv_next_%": round(f.loc[f["expiry_rank"] == 2, "atm_iv"].median() * 100, 2) if (f["expiry_rank"] == 2).any() else np.nan,
                 "atm_skew_front": round(f.loc[f["expiry_rank"] == 1, "atm_skew"].median(), 3) if len(f) else np.nan}
            summary.append(s)
            print(f"{ds}  fits {s['fits']:4d}  svi {s['svi_%']:5.1f}%  penalized {s['penalized_%']:4.1f}%  "
                  f"fallback {s['fallback_%']:4.1f}%  no_fit {s['no_fit_%']:4.1f}%  pts {s['median_points']:2d}  "
                  f"RMSE {s['median_rmse_volpts']:.3f} vp  in-spread {s['within_spread_%']:5.1f}%  "
                  f"butterfly viol {s['butterfly_violations']}  calendar viol {s['calendar_violations']}/{s['calendar_checked']}  "
                  f"ATM IV front {s['atm_iv_front_%']:5.2f}% next {s['atm_iv_next_%']:5.2f}%  skew {s['atm_skew_front']:+.3f}")
            # smile examples: first and last day, ~10:30 and ~15:00
            if d in (days[0], days[-1]):
                if pts is None:
                    pts = df[df["fresh"] & df["otm"] & (df["st_mid"] == 0) & (df["mid"] >= MIN_MID)]
                for hhmm in ("10:30", "15:00"):
                    target = pd.Timestamp(f"{ds} {hhmm}")
                    if res.empty:
                        continue
                    i = (res["ts"] - target).abs().idxmin()
                    row = res.loc[i]
                    p = pts[(pts["ts"] == row["ts"]) & (pts["expiry_dt"] == row["expiry_dt"])]
                    if len(p):
                        examples.append((f"{ds} {row['ts']:%H:%M}  (expiry {row['expiry_dt']:%d %b}, "
                                         f"T = {row['T'] * 365:.2f} days)", p, row))
        if examples:
            plot_smiles(inst, examples[:4])
    if summary:
        sm = pd.DataFrame(summary)
        os.makedirs(REPORTS, exist_ok=True)
        path = os.path.join(REPORTS, "iv_surface_diagnostics.csv")
        sm.to_csv(path, index=False)
        f_ = sm["butterfly_violations"].sum()
        print(f"\nTOTAL: {sm['fits'].sum():,} snapshot fits, butterfly violations in accepted fits: {f_}, "
              f"calendar checks: {sm['calendar_checked'].sum()} ({sm['calendar_violations'].sum()} violations)")
        if sm["calendar_checked"].sum() == 0:
            print("Calendar check: n/a - the logged universe quotes one expiry per snapshot.")
        print("Saved", path)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
