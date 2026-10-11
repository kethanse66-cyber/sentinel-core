"""SENTINEL Oct 8 - spread model: fill intensity lambda(delta) = A * exp(-kappa * delta).

Question: if I rest a quote delta rupees away from the mid, how often per second does it get filled?

Method (per option, per second, 09:20-15:25):
  1. Trades are detected from the cumulative `volume_traded` going up; the trade price is `last_price`.
     A trade above the previous mid is buyer-initiated (it would lift a resting SELL quote), below is
     seller-initiated (it would hit a resting BUY quote). Trades exactly at the mid are ambiguous and skipped.
  2. LIVE quote (the main result): SENTINEL re-centres its quotes every second, so each trade is measured
     against the mid just before it: reach = trade price - prior mid (buys), prior mid - trade price (sells).
     A sell quote at mid + delta is filled in a second iff some buy in that second has reach >= delta.
  3. P(fill in 1 s | delta) = share of option-seconds with reach >= delta.  Rate lambda = -ln(1 - P).
     Fit only for delta >= the median market half-spread (below it every trade at the touch fills you).
  3b. STALE quote (secondary, kept for the adverse-selection work): quote left at m_t + delta for H seconds.
     Far fills here mostly come from the price running through the quote, not from customers paying more.
  4. Fit ln lambda = ln A - kappa * delta by weighted least squares, per moneyness bucket
     (ATM / near / wing, by strike distance from the forward) and per day type (expiry day vs normal).
  5. GLFT optimal half-spread at zero inventory:
        delta* = (1/gamma) ln(1 + gamma/kappa) + 1/2 sqrt( sigma^2 gamma / (2 A kappa) * (1 + gamma/kappa)^(1 + kappa/gamma) )
     For small gamma the first term is ~1/kappa, the pure "fill vs earn" trade-off.

Caveat stated in every output: this assumes our quote is first in the queue at its price (optimistic).
Queue position is Oct 10.

Usage: python fill_intensity.py
Output: E:\\sentinel\\reports\\fill_intensity.csv, fill_intensity_<inst>.png
"""
import glob, json, os, sys
import numpy as np
import pandas as pd

BASE = r"C:\quant-data\sentinel"
REPORTS = r"E:\sentinel\reports"
CONFIG = r"E:\sentinel\config\greeks_glft.json"
INST = {"nifty": "clean", "banknifty": "clean_banknifty"}
EXCLUDE = {("banknifty", "2026-09-22"), ("nifty", "2026-10-08"), ("banknifty", "2026-10-08")}       # partial day (logger stopped 11:24)
H = 5                                         # seconds ahead a resting quote waits
DELTAS = np.round(np.arange(0.025, 5.0001, 0.025), 3)   # rupees from mid
MIN_FILLS = 30                                # points with fewer fills are too noisy to fit
P_MAX = 0.9                                   # beyond this the -ln(1-P) conversion saturates
GAMMAS = [1e-4, 1e-3, 1e-2, 1e-1]
COLS = ["instrument_token", "recv", "last_price", "volume_traded", "bid_price_1", "ask_price_1"]
BUCKETS = ["ATM", "near", "wing"]


def to_ist(s):
    if pd.api.types.is_numeric_dtype(s):
        mx = s.max()
        unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        s = pd.to_datetime(s, unit=unit, utc=True)
    else:
        s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def config_gamma():
    try:
        cfg = json.load(open(CONFIG))
    except Exception:
        return None, "config not found"
    flat = {}
    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + ".")
            else:
                flat[pre + k] = v
    walk(cfg)
    for k, v in flat.items():
        kl = k.lower()
        if "gamma" in kl and "lambda" not in kl and isinstance(v, (int, float)) and 0 < v < 10:
            return float(v), k
    return None, "no gamma key in config"


def day_probes(day_dir, tm_day, fwd):
    """Per option-second: mid, half-spread, up/down excursion over the next H seconds, bucket."""
    df = pd.read_parquet(day_dir, columns=COLS)
    df["recv"] = to_ist(df["recv"])
    opts = tm_day[tm_day["opt_type"].isin(["CE", "PE"])]
    df = df[df["instrument_token"].isin(opts["instrument_token"])].sort_values(["instrument_token", "recv"])
    out = []
    for tok, g in df.groupby("instrument_token", sort=False):
        g = g.reset_index(drop=True)
        ok = (g["bid_price_1"] > 0) & (g["ask_price_1"] >= g["bid_price_1"])
        mid = ((g["bid_price_1"] + g["ask_price_1"]) / 2).where(ok)
        prev_mid = mid.shift(1).ffill()
        dv = g["volume_traded"].diff()
        trade = (dv > 0) & prev_mid.notna() & (g["last_price"] > 0)
        buy = trade & (g["last_price"] > prev_mid + 1e-9)
        sell = trade & (g["last_price"] < prev_mid - 1e-9)
        sec = g["recv"].dt.floor("s")
        per = pd.DataFrame({
            "mid": mid.groupby(sec).last(),
            "half": ((g["ask_price_1"] - g["bid_price_1"]) / 2).where(ok).groupby(sec).last(),
            "buy_px": g["last_price"].where(buy).groupby(sec).max(),
            "sell_px": g["last_price"].where(sell).groupby(sec).min(),
            "reach_b": (g["last_price"] - prev_mid).where(buy).groupby(sec).max(),
            "reach_s": (prev_mid - g["last_price"]).where(sell).groupby(sec).max(),
            "n_buy": buy.groupby(sec).sum(), "n_sell": sell.groupby(sec).sum(),
            "n_amb": (trade & ~buy & ~sell).groupby(sec).sum(),
        })
        day = per.index[0].normalize()
        full = pd.date_range(day + pd.Timedelta("09:20:00"), day + pd.Timedelta("15:25:00"), freq="s")
        per = per.reindex(full)
        per["mid"] = per["mid"].ffill()
        per["half"] = per["half"].ffill()
        bp, sp = per["buy_px"].values, per["sell_px"].values
        n = len(per)
        pad_b = np.concatenate([bp, np.full(H, np.nan)])
        pad_s = np.concatenate([sp, np.full(H, np.nan)])
        # trades in seconds t+1 .. t+H
        win_b = np.lib.stride_tricks.sliding_window_view(pad_b[1:], H)[:n]
        win_s = np.lib.stride_tricks.sliding_window_view(pad_s[1:], H)[:n]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                up = np.nanmax(win_b, axis=1) - per["mid"].values
                dn = per["mid"].values - np.nanmin(win_s, axis=1)
        p = pd.DataFrame({"ts": per.index, "mid": per["mid"].values, "half": per["half"].values,
                          "up": up, "dn": dn, "reach_b": per["reach_b"].values, "reach_s": per["reach_s"].values,
                          "n_buy": per["n_buy"].fillna(0).values, "n_sell": per["n_sell"].fillna(0).values,
                          "n_amb": per["n_amb"].fillna(0).values})
        p = p[p["mid"].notna()]
        p["instrument_token"] = tok
        out.append(p)
    if not out:
        return None
    probes = pd.concat(out, ignore_index=True)
    probes = probes.merge(opts[["instrument_token", "strike", "opt_type", "expiry"]], on="instrument_token")
    probes["expiry"] = pd.to_datetime(probes["expiry"]).dt.normalize()
    # strike distance from the forward (forward per minute from build_iv output)
    probes["minute"] = probes["ts"].dt.floor("min")
    if fwd is not None and len(fwd):
        probes = probes.merge(fwd, left_on=["minute", "expiry"], right_on=["ts_min", "expiry"], how="left")
    else:
        probes["F"] = np.nan
    step = np.diff(np.sort(opts["strike"].unique())).min() if opts["strike"].nunique() > 1 else 50.0
    probes["F"] = probes["F"].fillna(probes.groupby("minute")["strike"].transform("median"))
    rank = np.rint((probes["strike"] - probes["F"]).abs() / step)
    probes["bucket"] = np.where(rank == 0, "ATM", np.where(rank <= 2, "near", "wing"))
    probes["expiry_day"] = probes["ts"].dt.normalize() == probes["expiry"]
    return probes[["ts", "instrument_token", "strike", "opt_type", "bucket", "expiry_day", "mid", "half",
                   "up", "dn", "reach_b", "reach_s", "n_buy", "n_sell", "n_amb"]]


def intensity_curve(up, dn, h):
    """lambda(delta) pooled over ask side (up) and bid side (dn), for a quote resting h seconds."""
    exc = np.concatenate([up, dn])
    n = len(exc)
    exc = np.where(np.isnan(exc), -np.inf, exc)
    exc.sort()
    fills = n - np.searchsorted(exc, DELTAS - 1e-9, side="left")
    p = fills / n
    with np.errstate(divide="ignore"):
        lam = -np.log1p(-np.minimum(p, 0.999999)) / h
    return p, lam, fills, n


def fit_curve(p, lam, fills, d_min=0.0):
    use = (fills >= MIN_FILLS) & (p <= P_MAX) & (lam > 0) & (DELTAS >= d_min - 1e-9)
    if use.sum() < 4:
        return np.nan, np.nan, np.nan, use
    x, y, w = DELTAS[use], np.log(lam[use]), np.sqrt(fills[use])
    W = np.diag(w)
    X = np.column_stack([np.ones_like(x), -x])
    beta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    yhat = X @ beta
    ss_res = np.sum(w * (y - yhat) ** 2)
    ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return float(np.exp(beta[0])), float(beta[1]), float(1 - ss_res / ss_tot), use


def glft_half_spread(A, kappa, sigma, gamma):
    if not (A > 0 and kappa > 0 and sigma > 0):
        return np.nan
    x = gamma / kappa
    term1 = np.log1p(x) / gamma
    term2 = 0.5 * np.sqrt(sigma ** 2 * gamma / (2 * A * kappa) * np.exp((1 + 1 / x) * np.log1p(x)))
    return float(term1 + term2)


def main():
    g_cfg, g_key = config_gamma()
    gammas = sorted(set(GAMMAS + ([g_cfg] if g_cfg else [])))
    print(f"risk aversion from config: {g_cfg} ({g_key})")
    print(f"assumption: quote is FIRST in queue at its price (optimistic; queue model is Oct 10). H = {H}s\n")
    rows, curves = [], {}
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        allp = []
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE or not glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
                continue
            tm_day = tm[tm["date"] == ds]
            if tm_day.empty:
                continue
            fwd = None
            ivp = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
            if os.path.exists(ivp):
                iv = pd.read_parquet(ivp, columns=["ts", "expiry_dt", "F"]).drop_duplicates(["ts", "expiry_dt"])
                fwd = pd.DataFrame({"ts_min": iv["ts"].values.astype("datetime64[ns]"),
                                    "expiry": pd.to_datetime(iv["expiry_dt"]).dt.normalize().values.astype("datetime64[ns]"),
                                    "F": iv["F"].values})
            p = day_probes(d, tm_day, fwd)
            if p is None:
                continue
            p["date"] = ds
            allp.append(p)
            nt = p[["n_buy", "n_sell", "n_amb"]].sum()
            print(f"{inst:9s} {ds}  option-seconds {len(p):8,}  trade-updates buy {int(nt.n_buy):6,} sell {int(nt.n_sell):6,} "
                  f"at-mid (skipped) {int(nt.n_amb):6,}")
        if not allp:
            continue
        P = pd.concat(allp, ignore_index=True)
        for (bucket, exp_day), g in P.groupby(["bucket", "expiry_day"]):
            half_med = float(g["half"].median())
            p_, lam, fills, n = intensity_curve(g["reach_b"].values, g["reach_s"].values, 1)
            A, kappa, r2, use = fit_curve(p_, lam, fills, d_min=half_med)
            ps, lams, fs, _ = intensity_curve(g["up"].values, g["dn"].values, H)
            A_st, k_st, r2_st, _ = fit_curve(ps, lams, fs)
            # option-price volatility: std of 1-second mid changes, per token-day, pooled
            dm = g.sort_values(["instrument_token", "date", "ts"]).groupby(["instrument_token", "date"])["mid"].diff()
            sigma = float(dm.std())
            row = {"inst": inst, "bucket": bucket, "expiry_day": bool(exp_day), "days": g["date"].nunique(),
                   "option_seconds": len(g), "trade_updates": int(g["n_buy"].sum() + g["n_sell"].sum()),
                   "A_per_s": A, "kappa_per_rs": kappa, "R2": r2, "fit_points": int(use.sum()),
                   "one_over_kappa_rs": 1 / kappa if kappa and kappa > 0 else np.nan,
                   "mkt_half_spread_rs": half_med, "median_mid_rs": float(g["mid"].median()),
                   "A_stale_per_s": A_st, "kappa_stale_per_rs": k_st,
                   "sigma_rs_per_sqrt_s": sigma,
                   "inv_kappa_over_sigma": (1 / kappa) / sigma if kappa and kappa > 0 and sigma > 0 else np.nan}
            for gm in gammas:
                tag = "cfg" if g_cfg and gm == g_cfg else f"{gm:g}"
                row[f"glft_half_spread_g{tag}"] = glft_half_spread(A, kappa, sigma, gm)
            rows.append(row)
            curves[(inst, bucket, bool(exp_day))] = (p_, lam, fills, use, A, kappa)
    if not rows:
        print("no data")
        return
    res = pd.DataFrame(rows)
    res["bucket"] = pd.Categorical(res["bucket"], BUCKETS, ordered=True)
    res = res.sort_values(["inst", "expiry_day", "bucket"])
    os.makedirs(REPORTS, exist_ok=True)
    res.to_csv(os.path.join(REPORTS, "fill_intensity.csv"), index=False)

    gcol = "glft_half_spread_gcfg" if "glft_half_spread_gcfg" in res.columns else "glft_half_spread_g0.001"
    print("\nFILL INTENSITY (live quote, re-centred every second)  lambda(delta) = A * exp(-kappa * delta)   [delta in Rs from mid]")
    print(f"{'inst':9s} {'day':7s} {'bucket':5s} {'A /s':>7s} {'kappa /Rs':>9s} {'R2':>5s} {'1/kappa Rs':>10s} "
          f"{'mkt half-spr':>12s} {'GLFT half-spr':>13s} {'mid Rs':>7s} {'sigma Rs/rt-s':>13s} {'(1/k)/sigma':>11s}")
    for _, r in res.iterrows():
        print(f"{r.inst:9s} {'expiry' if r.expiry_day else 'normal':7s} {r.bucket:5s} {r.A_per_s:7.3f} {r.kappa_per_rs:9.2f} "
              f"{r.R2:5.2f} {r.one_over_kappa_rs:10.3f} {r.mkt_half_spread_rs:12.3f} {r[gcol]:13.3f} "
              f"{r.median_mid_rs:7.1f} {r.sigma_rs_per_sqrt_s:13.3f} {r.inv_kappa_over_sigma:11.2f}")
    print("\nSTALE quote (left H seconds): kappa per bucket - far fills are mostly price running through the quote")
    for _, r in res.iterrows():
        print(f"  {r.inst:9s} {'expiry' if r.expiry_day else 'normal':7s} {r.bucket:5s} kappa_stale {r.kappa_stale_per_rs:6.2f}  "
              f"1/kappa_stale {1 / r.kappa_stale_per_rs if r.kappa_stale_per_rs > 0 else float('nan'):6.3f} Rs")
    print("\nDATA LIMIT: (1/k)/sigma near 1 means 1/kappa is about the 1-second price move, i.e. with ~1 book snapshot")
    print("per second the fit cannot separate customers paying through the touch from the price moving between")
    print("snapshots. Treat kappa and the GLFT half-spread as upper bounds, not trading parameters. Fills in the")
    print("replay come from the queue model (Oct 10), not from this curve.")
    print(f"\nGLFT half-spread column uses gamma = {g_cfg if g_cfg else 0.001}; all gammas are in fill_intensity.csv")
    print("Saved", os.path.join(REPORTS, "fill_intensity.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping figure")
        return
    for inst in res["inst"].unique():
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, exp_day in zip(axes, (False, True)):
            for bucket, mk in zip(BUCKETS, ("o", "s", "^")):
                key = (inst, bucket, exp_day)
                if key not in curves:
                    continue
                p_, lam, fills, use, A, kappa = curves[key]
                ok = fills >= MIN_FILLS
                line = ax.semilogy(DELTAS[ok], lam[ok], mk, ms=3, alpha=0.6, label=f"{bucket} data")[0]
                if np.isfinite(kappa):
                    xx = DELTAS[use]
                    ax.semilogy(xx, A * np.exp(-kappa * xx), "-", color=line.get_color(), lw=1.6,
                                label=f"{bucket} fit: A={A:.2f}/s, kappa={kappa:.1f}/Rs")
            ax.set_title(f"{inst.upper()} - {'expiry day' if exp_day else 'normal days'}", fontsize=10)
            ax.set_xlabel("quote distance from mid, delta (Rs)")
            ax.grid(alpha=0.25, which="both")
            ax.legend(fontsize=7)
        axes[0].set_ylabel("fill rate lambda (fills per second)")
        fig.suptitle("Fill intensity of a live quote (re-centred every second, first-in-queue assumption)",
                     fontsize=10.5)
        fig.tight_layout()
        path = os.path.join(REPORTS, f"fill_intensity_{inst}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("Saved", path)


if __name__ == "__main__":
    main()
