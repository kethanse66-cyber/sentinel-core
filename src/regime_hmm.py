"""SENTINEL Oct 12 - HMM stressed-regime probability (the 5th toxicity feature), trained on ONE YEAR of Dhan data.

v2: v1 trained on the 3-14 logged days before each day, so "stressed" drifted (one quiet week defined normal).
Now a 2-state Gaussian HMM (calm / stressed) is trained ONCE on the 1-year Dhan 1-minute history, using only days
BEFORE the first logged day (Sep 16). Every logged day is then a pure out-of-sample day: no look-ahead by
construction. Same method as the OFI paper (rank-transformed inputs, states labelled by volatility).

Features on 1-minute bars - chosen because they exist in BOTH the Dhan history and the EC2 logs:
    absret  |index log return over the last minute|                  basis points
    rv_5m   std of the last 5 one-minute index log returns            basis points
(v2 also used ATM implied vol; it made the HMM an expiry-day detector, because front-expiry ATM IV jumps
 mechanically as expiry nears. v2.1 uses index movement only; ATM IV is kept as a printed diagnostic.)
Each input is mapped through the TRAINING sample's empirical distribution, then to normal scores.

On the logged days, p_stressed at minute m uses the FORWARD filter (bars up to m only, never the smoothed
probability) and bars built from data at or before the minute stamp m; each second takes the latest minute at or
before it. BANKNIFTY uses its own Dhan history if present, otherwise the NIFTY regime (market-wide stress) at the
same timestamp - the summary says which.

Adds column p_stressed to C:\\quant-data\\sentinel\\toxicity\\<inst>\\date=<day>\\features.parquet
"""
import glob, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM
from replay import BASE, INST, EXCLUDE, REPORTS, to_ist
from toxicity_features import OUT, SPOT_TOKEN, grid_for

DHAN = os.path.join(BASE, "dhan")
FEATS = ["absret", "rv_5m"]          # atm_iv dropped in v2.1: near expiry it rises mechanically (T -> 0), so the HMM
                                     # learned "expiry day", not stress. atm_iv is still computed and printed as a diagnostic.
TRAIN_END = "2026-09-16"          # first logged day: training uses Dhan days strictly before it
warnings.filterwarnings("ignore")


def bar_features(day_df):
    """day_df: one day's minute rows with columns ts, spot, atm_iv (sorted). Returns the three features."""
    r = np.log(day_df["spot"]).diff() * 1e4
    out = pd.DataFrame({"ts": day_df["ts"].values,
                        "absret": r.abs().values,
                        "rv_5m": r.rolling(5, min_periods=3).std().values,
                        "atm_iv": day_df["atm_iv"].values})
    return out


def load_dhan(inst):
    """1-year Dhan minute history -> per-day feature frames (ATM call + put files)."""
    fc = os.path.join(DHAN, f"{inst}_ATM_call_1y.parquet")
    fp = os.path.join(DHAN, f"{inst}_ATM_put_1y.parquet")
    if not (os.path.exists(fc) and os.path.exists(fp)):
        return None
    c = pd.read_parquet(fc, columns=["timestamp", "spot", "iv"]).rename(columns={"iv": "iv_c"})
    p = pd.read_parquet(fp, columns=["timestamp", "iv"]).rename(columns={"iv": "iv_p"})
    d = c.merge(p, on="timestamp", how="left")
    d["ts"] = to_ist(d["timestamp"])
    iv = d[["iv_c", "iv_p"]].where(d[["iv_c", "iv_p"]] > 0)
    d["atm_iv"] = iv.mean(axis=1)
    d = d[(d["spot"] > 0)].sort_values("ts")
    days = {}
    for day, g in d.groupby(d["ts"].dt.normalize()):
        if len(g) >= 60:
            days[day.strftime("%Y-%m-%d")] = bar_features(g)
    return days


def logged_minutes(inst, d, ds):
    """Minute bars on a logged day from the EC2 data: spot at each minute stamp, ATM IV from build_iv.py."""
    iv_path = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
    if not os.path.exists(iv_path):
        return None
    v = pd.read_parquet(iv_path, columns=["ts", "strike", "opt_type", "expiry_dt", "S", "F", "iv_mid"])
    v["ts"] = pd.to_datetime(v["ts"]).astype("datetime64[ns]")
    v = v[v["iv_mid"] > 0]
    if v.empty:
        return None
    front = v.groupby("ts")["expiry_dt"].transform("min")
    v = v[v["expiry_dt"] == front].copy()
    v["dist"] = (v["strike"] - v["F"]).abs()
    atm = v[v["dist"] == v.groupby("ts")["dist"].transform("min")]
    m = atm.groupby("ts").agg(spot=("S", "first"), atm_iv=("iv_mid", "mean")).reset_index()
    m["atm_iv"] *= 100                                   # fraction -> volatility points, as in Dhan
    m = m[m["spot"] > 0].sort_values("ts")
    return bar_features(m)


def rank_normal(train_col, x):
    srt = np.sort(train_col[~np.isnan(train_col)])
    u = (np.searchsorted(srt, x, side="right") + 0.5) / (len(srt) + 1)
    return norm.ppf(np.clip(u, 1e-3, 1 - 1e-3))


def forward_filter(model, X):
    """P(state | bars up to t) - the causal filter, not the smoothed posterior."""
    logB = model._compute_log_likelihood(X)
    logA = np.log(model.transmat_ + 1e-300)
    la = np.log(model.startprob_ + 1e-300) + logB[0]
    out = np.empty_like(logB)
    out[0] = la - logsumexp(la)
    for i in range(1, len(X)):
        la = logsumexp(out[i - 1][:, None] + logA, axis=0) + logB[i]
        out[i] = la - logsumexp(la)
    return np.exp(out)


def train(days):
    tr = [b.dropna(subset=FEATS) for ds, b in sorted(days.items()) if ds < TRAIN_END]
    tr = [b for b in tr if len(b) > 30]
    T = pd.concat(tr, ignore_index=True)
    X = np.column_stack([rank_normal(T[c].values, T[c].values) for c in FEATS])
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=300, random_state=0)
    model.fit(X, lengths=[len(b) for b in tr])
    stressed = int(np.argmax(model.means_[:, FEATS.index("rv_5m")]))
    return model, stressed, T, len(tr)


def main():
    t0 = time.time()
    models, rows = {}, []
    for inst in INST:
        hist = load_dhan(inst)
        if hist is None:
            continue
        model, st, T, nd = train(hist)
        models[inst] = (model, st, T)
        stay = model.transmat_[st, st]
        lab = model.predict(np.column_stack([rank_normal(T[c].values, T[c].values) for c in FEATS]))
        calm, hot = T[lab != st], T[lab == st]
        print(f"{inst.upper():9s} HMM trained on {nd} Dhan days ({min(hist)} .. before {TRAIN_END})")
        print(f"          calm    : {len(calm) / len(T) * 100:4.1f}% of minutes, median 5-min vol {calm['rv_5m'].median():5.2f} bp, "
              f"median ATM IV {calm['atm_iv'].median():5.2f}")
        print(f"          stressed: {len(hot) / len(T) * 100:4.1f}% of minutes, median 5-min vol {hot['rv_5m'].median():5.2f} bp, "
              f"median ATM IV {hot['atm_iv'].median():5.2f}; stays stressed {stay * 100:.1f}% minute to minute "
              f"(avg spell {1 / max(1 - stay, 1e-9):.0f} min)")
    if not models:
        print("No Dhan history found in", DHAN)
        return
    regime_by_ts = {}
    for inst, sub in INST.items():
        src = inst if inst in models else "nifty"
        if src not in models:
            continue
        model, st, T = models[src]
        root = os.path.join(BASE, sub)
        print(f"\n===== {inst.upper()} =====  (regime from {src.upper()} Dhan-trained HMM)")
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(OUT, inst, f"date={ds}", "features.parquet")
            if (inst, ds) in EXCLUDE or not os.path.exists(feat):
                continue
            if src == inst:
                B = logged_minutes(inst, d, ds)
                p = np.full(0, np.nan) if B is None else np.full(len(B), np.nan)
                if B is not None:
                    ok = B[FEATS].notna().all(axis=1).values
                    if ok.sum() > 5:
                        X = np.column_stack([rank_normal(T[c].values, B[c].values[ok]) for c in FEATS])
                        p[ok] = forward_filter(model, X)[:, st]
                    regime_by_ts[(inst, ds)] = (B["ts"].values, p)
            else:
                if ("nifty", ds) not in regime_by_ts:
                    print(f"{ds}  no NIFTY regime for this day - p_stressed left empty")
                    continue
            ts_m, p = regime_by_ts.get((src, ds), (np.array([], dtype="datetime64[ns]"), np.array([])))
            F = pd.read_parquet(feat)
            sec_ts = grid_for(ds)[F["t"].values].values
            idx = np.searchsorted(ts_m, sec_ts, side="right") - 1      # latest minute stamp at or before the second
            p_sec = np.where(idx >= 0, p[np.clip(idx, 0, max(len(p) - 1, 0))] if len(p) else np.nan, np.nan)
            F["p_stressed"] = np.asarray(p_sec, dtype="float32")
            F.to_parquet(feat, index=False)
            frac = np.nanmean(p > 0.5) * 100 if len(p) else np.nan
            iv_med = rv_med = np.nan
            if src == inst and B is not None:
                iv_med, rv_med = np.nanmedian(B["atm_iv"]), np.nanmedian(B["rv_5m"])
            rows.append({"inst": inst, "date": ds, "regime_source": src, "stressed_pct": frac,
                         "mean_p": np.nanmean(p) if len(p) else np.nan, "median_atm_iv": iv_med, "median_rv_5m": rv_med})
            extra = f"   (day medians: ATM IV {iv_med:5.2f}, 5-min vol {rv_med:5.2f} bp)" if src == inst else ""
            print(f"{ds}  stressed {frac:5.1f}% of minutes, mean p {rows[-1]['mean_p']:.2f}{extra}  ({time.time() - t0:4.0f}s)")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "regime_hmm_summary.csv"), index=False)
        print("\nAdded p_stressed to every features.parquet; summary:", os.path.join(REPORTS, "regime_hmm_summary.csv"))


if __name__ == "__main__":
    main()
