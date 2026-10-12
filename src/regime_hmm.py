"""SENTINEL Oct 12 - HMM stressed-regime probability (the 5th toxicity feature), same method as the OFI paper.

A 2-state Gaussian HMM (calm / stressed) on 10-second bars of the index day:
    rv_1m   index realised volatility over the last 60 s (std of 1-second log returns, basis points)
    absret  |index log return| over the last 10 s (basis points)
    spread  median relative bid-ask spread across the options with a live book (basis points of mid)
Rank-transformed (each feature mapped through the TRAINING days' empirical distribution, then to normal scores),
because none of these is normally distributed - as in the paper.

No look-ahead, at two levels:
  * across days : the HMM for day D is fitted only on days BEFORE D (expanding window, at least
                  MIN_TRAIN_DAYS of them; earlier days get NaN). The rank transform also uses training days only.
  * within a day: p_stressed at bar t uses the FORWARD filter (bars up to t), never the smoothed
                  forward-backward probability, which would use the rest of the day.
States are labelled by the mean of rv_1m: the higher-volatility state is "stressed".

Adds column p_stressed to C:\\quant-data\\sentinel\\toxicity\\<inst>\\date=<day>\\features.parquet
(each second gets the probability of the latest 10-second bar ending at or before it).
"""
import glob, os, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from hmmlearn.hmm import GaussianHMM
from replay import BASE, INST, EXCLUDE, REPORTS, MAX_QUOTE_AGE_S, to_ist
from toxicity_features import OUT, SPOT_TOKEN, grid_for

BAR = 10                     # seconds per bar
MIN_TRAIN_DAYS = 3
FEATS = ["rv_1m", "absret", "spread"]
warnings.filterwarnings("ignore")


def day_bars(inst, d, ds, tm):
    """10-second bars of the three regime features for one day; column t = second index on the replay grid."""
    grid = grid_for(ds)
    n = len(grid)
    opts = set(tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]["instrument_token"])
    spot = SPOT_TOKEN[inst]
    df = pd.read_parquet(d, columns=["instrument_token", "recv", "last_price", "bid_price_1", "ask_price_1"])
    df = df[df["instrument_token"].isin(opts | {spot})]
    df["recv"] = to_ist(df["recv"])
    df["sec"] = df["recv"].dt.floor("s")
    df = df.sort_values("recv", kind="stable")
    sp = df[(df["instrument_token"] == spot) & (df["last_price"] > 0)]
    if sp.empty:
        return None
    S = sp.groupby("sec")["last_price"].last()
    S = S.reindex(grid.union(S.index)).ffill().reindex(grid).values
    r1 = np.diff(np.log(S), prepend=np.nan) * 1e4
    rv = pd.Series(r1).rolling(60, min_periods=30).std().values
    absret = np.abs(np.log(S) - np.log(np.roll(S, BAR))) * 1e4
    absret[:BAR] = np.nan
    # per-second relative spread for each option with a live book (updated within MAX_QUOTE_AGE_S)
    o = df[(df["instrument_token"] != spot) & (df["bid_price_1"] > 0) & (df["ask_price_1"] > df["bid_price_1"])]
    last = o.groupby(["instrument_token", "sec"])[["bid_price_1", "ask_price_1"]].last()
    spreads = []
    for tok, g in last.groupby(level=0):
        g = g.droplevel(0)
        upd = pd.Series(np.arange(len(g), dtype=float), index=g.index)
        g = g.reindex(grid.union(g.index)).ffill().reindex(grid)
        seen = pd.Series(np.where(grid.isin(upd.index), np.arange(n), np.nan)).ffill().values
        live = (np.arange(n) - seen) <= MAX_QUOTE_AGE_S
        mid = (g["bid_price_1"].values + g["ask_price_1"].values) / 2
        rel = (g["ask_price_1"].values - g["bid_price_1"].values) / mid * 1e4
        spreads.append(np.where(live, rel, np.nan))
    spread = np.nanmedian(np.vstack(spreads), axis=0) if spreads else np.full(n, np.nan)
    t = np.arange(BAR - 1, n, BAR)              # bar ending at second t (inclusive) -> known at end of second t
    B = pd.DataFrame({"t": t, "rv_1m": rv[t], "absret": absret[t], "spread": spread[t]})
    return B


def rank_normal(train_col, x):
    """Empirical CDF of the training sample, then the normal quantile (scores in about -3..3)."""
    srt = np.sort(train_col[~np.isnan(train_col)])
    u = (np.searchsorted(srt, x, side="right") + 0.5) / (len(srt) + 1)
    return norm.ppf(np.clip(u, 1e-3, 1 - 1e-3))


def forward_filter(model, X):
    """P(state | bars up to t) for every t - the causal filter, not the smoothed posterior."""
    logB = model._compute_log_likelihood(X)
    logA = np.log(model.transmat_ + 1e-300)
    la = np.log(model.startprob_ + 1e-300) + logB[0]
    out = np.empty_like(logB)
    out[0] = la - logsumexp(la)
    for i in range(1, len(X)):
        la = logsumexp(out[i - 1][:, None] + logA, axis=0) + logB[i]
        out[i] = la - logsumexp(la)
    return np.exp(out)


def main():
    t0 = time.time()
    rows = []
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm_path = os.path.join(root, "token_map.parquet")
        if not os.path.exists(tm_path):
            continue
        tm = pd.read_parquet(tm_path)
        tm["date"] = tm["date"].astype(str).str[:10]
        days = []
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(OUT, inst, f"date={ds}", "features.parquet")
            if (inst, ds) in EXCLUDE or not os.path.exists(feat):
                continue
            B = day_bars(inst, d, ds, tm)
            if B is not None:
                days.append((ds, feat, B))
        print(f"\n===== {inst.upper()} =====  ({len(days)} days with features)")
        for i, (ds, feat, B) in enumerate(days):
            F = pd.read_parquet(feat)
            p_bar = np.full(len(B), np.nan)
            note = f"burn-in (needs {MIN_TRAIN_DAYS} earlier days)"
            if i >= MIN_TRAIN_DAYS:
                train = pd.concat([b for _, _, b in days[:i]], ignore_index=True).dropna(subset=FEATS)
                Xtr = np.column_stack([rank_normal(train[c].values, train[c].values) for c in FEATS])
                model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=200, random_state=0)
                model.fit(Xtr)
                stressed = int(np.argmax(model.means_[:, FEATS.index("rv_1m")]))
                ok = B[FEATS].notna().all(axis=1).values
                if ok.sum() > 10:
                    Xte = np.column_stack([rank_normal(train[c].values, B[c].values[ok]) for c in FEATS])
                    p_bar[ok] = forward_filter(model, Xte)[:, stressed]
                stay = model.transmat_[stressed, stressed]
                note = (f"trained on {i} earlier days; stressed {np.nanmean(p_bar > 0.5) * 100:4.1f}% of bars, "
                        f"mean p {np.nanmean(p_bar):.2f}, stays stressed {stay * 100:4.1f}% bar to bar "
                        f"(avg spell {BAR / max(1 - stay, 1e-9) / 60:4.1f} min)")
                rows.append({"inst": inst, "date": ds, "train_days": i, "stressed_pct": np.nanmean(p_bar > 0.5) * 100,
                             "mean_p": np.nanmean(p_bar), "p_stay_stressed": stay})
            # each second takes the latest bar ending at or before it
            idx = np.searchsorted(B["t"].values, F["t"].values, side="right") - 1
            p_sec = np.where(idx >= 0, p_bar[np.clip(idx, 0, None)], np.nan)
            F["p_stressed"] = p_sec.astype("float32")
            F.to_parquet(feat, index=False)
            print(f"{ds}  {note}  ({time.time() - t0:4.0f}s)")
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "regime_hmm_summary.csv"), index=False)
        print("\nAdded p_stressed to every features.parquet; summary:", os.path.join(REPORTS, "regime_hmm_summary.csv"))


if __name__ == "__main__":
    main()
