"""SENTINEL Oct 13 - does the danger meter predict bad fills? (development days only)

For every queue-model fill (proportional scenario, strategy STRAT) at second s, join the toxicity features
known at the END of second s-1 - the moment our quote was set (replay timing: quote at end of t, fill in t+1).
Outcome: total_60s = spread capture + 60 s adverse markout, Rs per lot (+ = good for us).

Features, "aligned" with the side of the fill so that HIGH = danger for THIS fill:
  stale_aligned  = -side * stale_lag        index moved toward the side we are quoting (stale ask / stale bid)
  ofi_aligned    = -side * ofi_5s_z         order flow pushing the price through our quote
  spot_aligned   = -side * sign(delta) * spot_ret_2s
  p_stressed     calm/stressed regime (HMM)          (not directional)
  |iv_chg_5m|, |oi_chg_5m|, rv_ratio                  (not directional)
  combined A     equal-weight average of the rank scores of stale, ofi and spot (aligned) + p_stressed.
                 No fitting: nothing is tuned on the data, so there is nothing to overfit.

Tests
  1. Deciles  : mean total_60s per decile of each feature (top decile = most dangerous moments).
  2. IC       : Spearman correlation of feature vs total_60s per day; mean over days and t-stat across days.
  3. Direction: stale_lag pointing AT our side should hurt; pointing AWAY should not (mechanism check).
  4. Placebo  : the same IC after shuffling the feature within each day (20 shuffles) - must be about zero.
  5. OI       : does OI change add anything after controlling for OFI, volatility and regime? (OLS, day-clustered t)
Output: E:\\sentinel\\reports\\toxicity_validation.csv, toxicity_deciles.csv, toxicity_deciles.png (hero figure 2)
"""
import glob, os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from replay import BASE, REPORTS, LOT
from toxicity_features import OUT as FEAT_DIR

FILLS = os.path.join(BASE, "replay", "queue")
STRAT = "T0"
DEV_LAST_DAY = "2026-10-15"           # development days only; Oct 16 onward is test data, never used here
N_PLACEBO = 20
FEATS = ["stale_aligned", "ofi_aligned", "spot_aligned", "p_stressed", "abs_iv_chg", "abs_oi_chg", "rv_ratio", "combined_A"]
LABEL = {"stale_aligned": "Stale quote vs index (aligned)", "ofi_aligned": "Option OFI (aligned)",
         "spot_aligned": "Index move, 2 s (aligned)", "p_stressed": "Stressed regime (HMM)",
         "abs_iv_chg": "|IV change, 5 min|", "abs_oi_chg": "|OI change, 5 min|", "rv_ratio": "Index vol vs normal",
         "combined_A": "Combined danger score A"}


def load(inst):
    rows = []
    for f in sorted(glob.glob(os.path.join(FILLS, f"fills_{inst}_*.parquet"))):
        ds = f.rsplit("_", 1)[-1].replace(".parquet", "")
        if ds > DEV_LAST_DAY:
            continue
        feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
        if not os.path.exists(feat):
            continue
        fl = pd.read_parquet(f)
        fl = fl[fl["strategy"] == STRAT]
        fl = fl[fl["mo_60s"].notna()].copy()
        if fl.empty:
            continue
        fl["tf"] = fl["t"] - 1                                    # features known when the quote was set
        F = pd.read_parquet(feat)
        cols = [c for c in ["token", "t", "stale_lag", "ofi_5s_z", "spot_ret_2s", "delta", "p_stressed",
                            "iv_chg_5m", "oi_chg_5m", "rv_ratio"] if c in F.columns]
        m = fl.merge(F[cols].rename(columns={"t": "tf"}), on=["token", "tf"], how="left")
        m["date"] = ds
        rows.append(m)
    if not rows:
        return None
    D = pd.concat(rows, ignore_index=True)
    s = D["side"].astype(float)
    D["total_60s"] = D["spread_capture"] + D["mo_60s"]
    D["stale_aligned"] = -s * D["stale_lag"] * LOT[inst]          # Rs per lot
    D["ofi_aligned"] = -s * D["ofi_5s_z"]
    D["spot_aligned"] = -s * np.sign(D["delta"]) * D["spot_ret_2s"]
    D["abs_iv_chg"] = D["iv_chg_5m"].abs() if "iv_chg_5m" in D else np.nan
    D["abs_oi_chg"] = D["oi_chg_5m"].abs() if "oi_chg_5m" in D else np.nan
    if "p_stressed" not in D:
        D["p_stressed"] = np.nan
    parts = []
    for c in ["stale_aligned", "ofi_aligned", "spot_aligned", "p_stressed"]:
        parts.append(D.groupby("date")[c].rank(pct=True))            # rank within day: no cross-day leakage
    D["combined_A"] = pd.concat(parts, axis=1).mean(axis=1, skipna=True)
    return D


def daily_ic(D, col, shuffle_rng=None):
    ics = []
    for ds, g in D.groupby("date"):
        x = g[col].values
        ok = ~np.isnan(x) & ~np.isnan(g["total_60s"].values)
        if ok.sum() < 200:
            continue
        xv = x[ok].copy()
        if shuffle_rng is not None:
            shuffle_rng.shuffle(xv)
        ics.append(spearmanr(xv, g["total_60s"].values[ok])[0])
    ics = np.array([v for v in ics if not np.isnan(v)])
    if len(ics) == 0:
        return np.nan, np.nan, 0
    if len(ics) < 3:
        return ics.mean(), np.nan, len(ics)
    return ics.mean(), ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))), len(ics)


def deciles(D, col):
    g = D[[col, "total_60s"]].dropna()
    if len(g) < 1000:
        return None
    g = g.assign(dec=pd.qcut(g[col].rank(method="first"), 10, labels=range(1, 11)))
    return g.groupby("dec", observed=True).agg(feature_mean=(col, "mean"), total_60s=("total_60s", "mean"),
                                               fills=("total_60s", "size")).reset_index()


def ols_clustered(y, X, groups):
    """OLS with standard errors clustered by day."""
    X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = np.zeros((X.shape[1], X.shape[1]))
    for gval in np.unique(groups):
        idx = groups == gval
        u = X[idx].T @ e[idx]
        meat += np.outer(u, u)
    G = len(np.unique(groups))
    V = XtX_inv @ meat @ XtX_inv * G / max(G - 1, 1)
    return b, b / np.sqrt(np.diag(V))


def main():
    rng = np.random.default_rng(0)
    res, dec_rows = [], []
    for inst in LOT:
        D = load(inst)
        if D is None:
            continue
        nd = D["date"].nunique()
        base = D["total_60s"].mean()
        print(f"\n===== {inst.upper()}  strategy {STRAT}: {len(D):,} fills on {nd} development days, "
              f"average {base:+.1f} Rs per lot per fill (before costs) =====")
        print(f"{'feature':32s} {'IC':>7s} {'t (days)':>8s} {'placebo IC':>10s} {'placebo p':>9s} "
              f"{'safest 10%':>10s} {'riskiest 10%':>12s} {'gap':>7s}")
        for col in FEATS:
            if col not in D or D[col].notna().sum() < 1000:
                continue
            ic, t, n = daily_ic(D, col)
            plac = [daily_ic(D, col, rng)[0] for _ in range(N_PLACEBO)]
            p = (np.sum(np.abs(plac) >= abs(ic)) + 1) / (N_PLACEBO + 1) if not np.isnan(ic) else np.nan
            dq = deciles(D, col)
            lo = dq["total_60s"].iloc[0] if dq is not None else np.nan
            hi = dq["total_60s"].iloc[-1] if dq is not None else np.nan
            res.append({"inst": inst, "feature": col, "ic": ic, "t_days": t, "days": n,
                        "placebo_ic_mean": np.nanmean(plac), "placebo_p": p,
                        "safest_decile_rs": lo, "riskiest_decile_rs": hi, "gap_rs": hi - lo,
                        "coverage_pct": D[col].notna().mean() * 100})
            if dq is not None:
                dq.insert(0, "feature", col); dq.insert(0, "inst", inst)
                dec_rows.append(dq)
            print(f"{LABEL[col]:32s} {ic:+7.3f} {t:8.1f} {np.nanmean(plac):+10.3f} {p:9.2f} "
                  f"{lo:+10.1f} {hi:+12.1f} {hi - lo:+7.1f}")
        # direction check on the stale-quote signal
        g = D.dropna(subset=["stale_lag"])
        big = g["stale_lag"].abs() * LOT[inst] >= 20                     # index moved enough to matter (Rs 20 / lot)
        toward = big & (g["stale_aligned"] > 0)
        away = big & (g["stale_aligned"] < 0)
        print(f"\nDirection check (stale quote >= Rs 20/lot behind the index):")
        print(f"  index moved TOWARD the side we were quoting : {toward.sum():8,} fills, average {g.loc[toward, 'total_60s'].mean():+7.1f} Rs/lot")
        print(f"  index moved AWAY from it                    : {away.sum():8,} fills, average {g.loc[away, 'total_60s'].mean():+7.1f} Rs/lot")
        print(f"  quote up to date (< Rs 20 behind)           : {(~big).sum():8,} fills, average {g.loc[~big, 'total_60s'].mean():+7.1f} Rs/lot")
        res.append({"inst": inst, "feature": "direction_check", "toward_rs": g.loc[toward, "total_60s"].mean(),
                    "away_rs": g.loc[away, "total_60s"].mean(), "fresh_rs": g.loc[~big, "total_60s"].mean(),
                    "toward_n": int(toward.sum()), "away_n": int(away.sum())})
        # OI incremental test
        need = ["abs_oi_chg", "ofi_aligned", "rv_ratio", "p_stressed", "total_60s"]
        h = D.dropna(subset=need)
        if len(h) > 5000:
            Z = (h[need[:-1]] - h[need[:-1]].mean()) / h[need[:-1]].std()
            b, tt = ols_clustered(h["total_60s"].values, Z.values, h["date"].values)
            print(f"\nOI test: effect of 1 std more |OI change| = {b[1]:+.2f} Rs/lot per fill (t = {tt[1]:+.1f}, day-clustered), "
                  f"controlling for OFI, index vol and regime")
            res.append({"inst": inst, "feature": "oi_incremental", "coef_rs_per_sd": b[1], "t_clustered": tt[1]})
    if not res:
        print("No fills/features found - run queue_model.py and toxicity_features.py first.")
        return
    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame(res).to_csv(os.path.join(REPORTS, "toxicity_validation.csv"), index=False)
    if dec_rows:
        Q = pd.concat(dec_rows, ignore_index=True)
        Q.to_csv(os.path.join(REPORTS, "toxicity_deciles.csv"), index=False)
        figure(Q)
    print("\nIC = Spearman correlation per day, averaged; negative = higher danger -> worse fill (what we want).")
    print("placebo p = share of 20 within-day shuffles at least as strong: small (e.g. 0.05) = real, large = noise.")
    print("Saved", os.path.join(REPORTS, "toxicity_validation.csv"), "and toxicity_deciles.png")


def figure(Q):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    COLOR = {"nifty": "#2a78d6", "banknifty": "#eb6834"}
    show = ["stale_aligned", "combined_A"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, col in zip(axes, show):
        ax.set_facecolor(SURFACE)
        sub = Q[Q["feature"] == col]
        insts = list(sub["inst"].unique())
        w = 0.8 / max(len(insts), 1)
        for i, inst in enumerate(insts):
            g = sub[sub["inst"] == inst]
            x = g["dec"].astype(int).values + (i - (len(insts) - 1) / 2) * w
            ax.bar(x, g["total_60s"].values, width=w * 0.92, color=COLOR.get(inst, INK2), label=inst.upper())
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(LABEL[col], color=INK, fontsize=10, loc="left")
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("decile of the signal (1 = safest, 10 = most dangerous)", color=INK2, fontsize=8.5)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
    axes[0].set_ylabel("Rs per lot per fill (spread + 60 s markout)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5)
    fig.suptitle("Do our fills get worse when the danger signal is high? (development days)", color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORTS, "toxicity_deciles.png"), facecolor=SURFACE)


if __name__ == "__main__":
    main()
