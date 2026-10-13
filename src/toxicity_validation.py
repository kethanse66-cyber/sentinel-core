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
  combined A     equal-weight average of the within-day rank scores of stale, ofi, spot (aligned) + p_stressed.
                 Defined BEFORE seeing results. A fill gets a score only if ALL 4 parts exist (no mixing of
                 2-part and 4-part averages). No fitting, so nothing to overfit.
  combined B     the same without OFI (3 parts). Chosen AFTER seeing that OFI's IC is ~0 on development days,
                 so treat it as a hypothesis for the Oct 16+ test days, not as evidence.

Tests
  1. Deciles  : mean total_60s per decile of each feature (top decile = most dangerous moments).
  2. IC       : Spearman correlation of feature vs total_60s per day; mean over days and t-stat across days.
     sign-flip p: exact test on the daily ICs (all 2^days sign patterns) - treats each DAY as one observation,
                  so it is not fooled by thousands of correlated fills within a day.
  3. Direction: stale_lag pointing AT our side should hurt; pointing AWAY should not (mechanism check).
  4. Placebo  : the same IC after CIRCULARLY SHIFTING the feature in time within each day (N_PLACEBO shifts).
                A shift keeps the feature's own clustering (calm stretches, busy bursts) but breaks its timing
                link to the fills - a stricter placebo than a plain shuffle. Smallest possible p = 1/(N+1).
  5. OI       : does OI change add anything after controlling for OFI, volatility and regime? OLS with
                day-clustered t, p-value from t(G-1), and a wild-cluster bootstrap p (Rademacher, null imposed),
                which stays honest with only ~15 day-clusters.
Output: E:\\sentinel\\reports\\toxicity_validation.csv, toxicity_deciles.csv, toxicity_deciles.png (hero figure 2)
"""
import glob, itertools, os, time
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.stats import t as t_dist
from replay import BASE, REPORTS, LOT, EXCLUDE
from toxicity_features import OUT as FEAT_DIR

FILLS = os.path.join(BASE, "replay", "queue")
STRAT = "T0"
DEV_LAST_DAY = "2026-10-15"           # development days only; Oct 16 onward is test data, never used here
N_PLACEBO = 999
N_WILD = 999
MIN_FILLS_DAY = 200
FEATS = ["stale_aligned", "ofi_aligned", "spot_aligned", "p_stressed", "abs_iv_chg", "abs_oi_chg", "rv_ratio",
         "combined_A", "combined_B"]
LABEL = {"stale_aligned": "Stale quote vs index (aligned)", "ofi_aligned": "Option OFI (aligned)",
         "spot_aligned": "Index move, 2 s (aligned)", "p_stressed": "Stressed regime (HMM)",
         "abs_iv_chg": "|IV change, 5 min|", "abs_oi_chg": "|OI change, 5 min|", "rv_ratio": "Index vol vs normal",
         "combined_A": "Combined danger score A", "combined_B": "Combined B (no OFI, post hoc)"}


def load(inst):
    rows = []
    for f in sorted(glob.glob(os.path.join(FILLS, f"fills_{inst}_*.parquet"))):
        ds = f.rsplit("_", 1)[-1].replace(".parquet", "")
        if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE:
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
        m = fl.merge(F[cols].rename(columns={"t": "tf"}), on=["token", "tf"], how="left", indicator=True)
        m["row_found"] = m.pop("_merge").eq("both")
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
    R = {c: D.groupby("date")[c].rank(pct=True)                      # rank within day: no cross-day leakage
         for c in ["stale_aligned", "ofi_aligned", "spot_aligned", "p_stressed"]}
    A = pd.concat([R[c] for c in ["stale_aligned", "ofi_aligned", "spot_aligned", "p_stressed"]], axis=1)
    B = pd.concat([R[c] for c in ["stale_aligned", "spot_aligned", "p_stressed"]], axis=1)
    D["combined_A"] = A.mean(axis=1, skipna=False)                    # all 4 parts required
    D["combined_B"] = B.mean(axis=1, skipna=False)                    # all 3 parts required
    D["combined_A_parts"] = A.notna().sum(axis=1)
    return D


def day_arrays(D, col):
    """Per day (time order): within-day ranks of feature and outcome, standardised (mean 0, sd 1).
    Then Spearman IC of a day = mean(rx * ry)."""
    g = D.loc[D[col].notna() & D["total_60s"].notna(), ["date", "t", col, "total_60s"]].sort_values(["date", "t"], kind="stable")
    rx, ry, starts, ends, dates = [], [], [], [], []
    pos = 0
    for ds, h in g.groupby("date", sort=True):
        if len(h) < MIN_FILLS_DAY:
            continue
        a = h[col].rank().values; b = h["total_60s"].rank().values
        if a.std() == 0 or b.std() == 0:
            continue
        rx.append((a - a.mean()) / a.std()); ry.append((b - b.mean()) / b.std())
        starts.append(pos); pos += len(h); ends.append(pos); dates.append(ds)
    if not rx:
        return None
    return np.concatenate(rx), np.concatenate(ry), np.array(starts), np.array(ends), dates


@njit(parallel=True, cache=True)
def shifted_ic(rx, ry, starts, ends, offs):
    """Mean-over-days IC with the feature circularly shifted by offs[b, d] inside day d (offs = 0: the real IC)."""
    B, nd = offs.shape
    out = np.empty(B)
    for b in prange(B):
        tot = 0.0
        for d in range(nd):
            s0 = starts[d]; n = ends[d] - s0; k = offs[b, d] % n
            acc = 0.0
            for i in range(n):
                j = i + k
                if j >= n:
                    j -= n
                acc += rx[s0 + j] * ry[s0 + i]
            tot += acc / n
        out[b] = tot / nd
    return out


def sign_flip_p(ics):
    """Exact two-sided sign-flip test of mean daily IC = 0 (each day = one observation)."""
    n = len(ics)
    if n < 5:
        return np.nan
    if n <= 20:
        S = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        S = np.random.default_rng(1).choice((1.0, -1.0), size=(200000, n))
    return float((np.abs(S @ ics) >= abs(ics.sum()) - 1e-12).mean())


def ic_tests(D, col, rng):
    arr = day_arrays(D, col)
    if arr is None:
        return None
    rx, ry, starts, ends, dates = arr
    n = ends - starts
    ics = np.array([(rx[a:b] * ry[a:b]).mean() for a, b in zip(starts, ends)])
    ic = ics.mean()
    tval = ic / (ics.std(ddof=1) / np.sqrt(len(ics))) if len(ics) >= 3 else np.nan
    # circular shifts between 10% and 90% of the day's fills, so the shifted feature is far from its real time
    offs = (n * rng.uniform(0.1, 0.9, size=(N_PLACEBO, len(n)))).astype(np.int64)
    null = shifted_ic(rx, ry, starts, ends, offs)
    p_shift = (np.sum(np.abs(null) >= abs(ic)) + 1) / (N_PLACEBO + 1)
    return {"ic": ic, "t_days": tval, "days": len(ics), "ic_pos_days": int((ics > 0).sum()),
            "p_days_t": 2 * t_dist.sf(abs(tval), len(ics) - 1) if not np.isnan(tval) else np.nan,
            "p_signflip": sign_flip_p(ics), "placebo_ic_mean": null.mean(), "placebo_ic_sd": null.std(),
            "placebo_p": p_shift}


def deciles(D, col):
    g = D[[col, "total_60s"]].dropna()
    if len(g) < 1000:
        return None
    g = g.assign(dec=pd.qcut(g[col].rank(method="first"), 10, labels=range(1, 11)))
    return g.groupby("dec", observed=True).agg(feature_mean=(col, "mean"), total_60s=("total_60s", "mean"),
                                               fills=("total_60s", "size")).reset_index()


def ols_clustered(y, X, groups):
    """OLS with standard errors clustered by day (CR1). X without the intercept."""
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
    return b, b / np.sqrt(np.diag(V)), G


def wild_cluster_p(y, X, groups, j, B, rng):
    """Wild-cluster bootstrap p for coefficient j of X (X without intercept); Rademacher weights, null b_j = 0
    imposed (WCR, Cameron-Gelbach-Miller 2008). Works on per-day sums, so it is fast even with millions of rows."""
    Xf = np.column_stack([np.ones(len(y)), X]); k = Xf.shape[1]; jj = j + 1
    Xr = np.delete(Xf, jj, axis=1)
    br = np.linalg.lstsq(Xr, y, rcond=None)[0]
    fit_r = Xr @ br; e_r = y - fit_r
    XtX_inv = np.linalg.pinv(Xf.T @ Xf)
    gs = np.unique(groups); G = len(gs)
    Af = np.array([Xf[groups == g].T @ fit_r[groups == g] for g in gs])      # G x k
    Ae = np.array([Xf[groups == g].T @ e_r[groups == g] for g in gs])
    XX = np.array([Xf[groups == g].T @ Xf[groups == g] for g in gs])         # G x k x k
    c = G / (G - 1)

    def tstat(w):
        Xy = Af + w[:, None] * Ae                         # per-day X'y*
        b = XtX_inv @ Xy.sum(0)
        u = Xy - XX @ b                                   # per-day score X_g'(y* - X_g b)
        V = XtX_inv @ (u.T @ u) @ XtX_inv * c
        return b[jj] / np.sqrt(V[jj, jj])

    # the observed t: y = fit_r + 1 * e_r
    t_obs = tstat(np.ones(G))
    if G <= 12:
        W = np.array(list(itertools.product((1.0, -1.0), repeat=G)))
    else:
        W = rng.choice((1.0, -1.0), size=(B, G))
    tb = np.array([tstat(w) for w in W])
    return float((np.abs(tb) >= abs(t_obs)).mean()), t_obs


def main():
    rng = np.random.default_rng(0)
    t0 = time.time()
    res, dec_rows, stale_rows = [], [], []
    for inst in LOT:
        D = load(inst)
        if D is None:
            continue
        nd = D["date"].nunique()
        base = D["total_60s"].mean()
        print(f"\n===== {inst.upper()}  strategy {STRAT}: {len(D):,} fills on {nd} development days "
              f"({D['date'].min()} to {D['date'].max()}; test days after {DEV_LAST_DAY} never loaded), "
              f"average {base:+.1f} Rs per lot per fill (before costs) =====")
        found = D["row_found"].mean() * 100
        print(f"join check: {found:.1f}% of fills found a feature row at t-1 (same token); "
              f"stale_lag known for {D['stale_lag'].notna().mean() * 100:.1f}%")
        ca = D["combined_A_parts"].value_counts().sort_index()
        print("combined A parts available per fill: " + ", ".join(f"{int(k)} parts {v / len(D) * 100:.1f}%" for k, v in ca.items())
              + "  -> score only when all 4")
        print(f"{'feature':32s} {'IC':>7s} {'t(days)':>7s} {'days +':>6s} {'signflip p':>10s} {'shift p':>8s} "
              f"{'safest 10%':>10s} {'riskiest 10%':>12s} {'gap':>7s} {'cover':>6s}")
        for col in FEATS:
            if col not in D or D[col].notna().sum() < 1000:
                continue
            r = ic_tests(D, col, rng)
            if r is None:
                continue
            dq = deciles(D, col)
            lo = dq["total_60s"].iloc[0] if dq is not None else np.nan
            hi = dq["total_60s"].iloc[-1] if dq is not None else np.nan
            cover = D[col].notna().mean() * 100
            res.append({"inst": inst, "feature": col, **r, "safest_decile_rs": lo, "riskiest_decile_rs": hi,
                        "gap_rs": hi - lo, "coverage_pct": cover})
            if dq is not None:
                dq.insert(0, "feature", col); dq.insert(0, "inst", inst)
                dec_rows.append(dq)
            print(f"{LABEL[col]:32s} {r['ic']:+7.3f} {r['t_days']:7.1f} {r['ic_pos_days']:3d}/{r['days']:<2d} "
                  f"{r['p_signflip']:10.4f} {r['placebo_p']:8.3f} {lo:+10.1f} {hi:+12.1f} {hi - lo:+7.1f} {cover:5.0f}%")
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
        # clean stale buckets for the figure (deciles 4-6 are all "not behind" ties, so they carry no information)
        edges = [-np.inf, -20, -2, 2, 20, np.inf]
        bk = pd.cut(g["stale_aligned"], edges, labels=range(5), right=False)
        sb = g.groupby(bk, observed=True)["total_60s"].agg(total_60s="mean", fills="size").reset_index()
        sb = sb.rename(columns={"stale_aligned": "bucket"}); sb.insert(0, "inst", inst)
        stale_rows.append(sb)
        # OI incremental test
        need = ["abs_oi_chg", "ofi_aligned", "rv_ratio", "p_stressed", "total_60s"]
        h = D.dropna(subset=need)
        if len(h) > 5000:
            Z = (h[need[:-1]] - h[need[:-1]].mean()) / h[need[:-1]].std()
            y, X, grp = h["total_60s"].values, Z.values, h["date"].values
            b, tt, G = ols_clustered(y, X, grp)
            p_t = 2 * t_dist.sf(abs(tt[1]), G - 1)
            p_wild, _ = wild_cluster_p(y, X, grp, 0, N_WILD, rng)
            print(f"\nOI test ({G} days = {G} independent clusters, {len(h):,} fills): 1 std more |OI change| = "
                  f"{b[1]:+.2f} Rs/lot per fill, clustered t = {tt[1]:+.1f}, p(t, {G - 1} df) = {p_t:.3f}, "
                  f"wild-cluster bootstrap p = {p_wild:.3f}")
            print("   (controls: OFI, index vol ratio, regime. With ~15 clusters trust the bootstrap p, not the t.)")
            res.append({"inst": inst, "feature": "oi_incremental", "coef_rs_per_sd": b[1], "t_clustered": tt[1],
                        "clusters": G, "p_t_G-1": p_t, "p_wild_cluster": p_wild, "fills": len(h)})
    if not res:
        print("No fills/features found - run queue_model.py and toxicity_features.py first.")
        return
    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame(res).to_csv(os.path.join(REPORTS, "toxicity_validation.csv"), index=False)
    if dec_rows:
        Q = pd.concat(dec_rows, ignore_index=True)
        Q.to_csv(os.path.join(REPORTS, "toxicity_deciles.csv"), index=False)
        SB = pd.concat(stale_rows, ignore_index=True)
        SB.to_csv(os.path.join(REPORTS, "toxicity_stale_buckets.csv"), index=False)
        figure(Q, SB)
    print("\nIC = Spearman correlation per day, averaged; negative = higher danger -> worse fill (what we want).")
    print("t(days), days + and sign-flip p treat each DAY as one observation (the honest sample size).")
    print(f"shift p = share of {N_PLACEBO} time-shifted placebos at least as strong (smallest possible {1 / (N_PLACEBO + 1):.3f}).")
    print("Saved", os.path.join(REPORTS, "toxicity_validation.csv"), "toxicity_deciles.csv and toxicity_deciles.png",
          f"({time.time() - t0:.0f}s)")


STALE_BUCKETS = ["index moved\nAWAY >= Rs 20", "away\nRs 2-20", "quote up\nto date", "toward\nRs 2-20",
                 "index moved\nTOWARD >= Rs 20"]


def figure(Q, SB):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
    COLOR = {"nifty": "#2a78d6", "banknifty": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    def bars(ax, sub, key):
        insts = list(sub["inst"].unique())
        w = 0.8 / max(len(insts), 1)
        for i, inst in enumerate(insts):
            g = sub[sub["inst"] == inst].sort_values(key)
            x = g[key].astype(int).values + (i - (len(insts) - 1) / 2) * w
            ax.bar(x, g["total_60s"].values, width=w * 0.92, color=COLOR.get(inst, INK2), label=inst.upper())
        ax.set_facecolor(SURFACE)
        ax.axhline(0, color=INK2, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)

    ax = axes[0]
    bars(ax, SB, "bucket")
    ax.set_xticks(range(5)); ax.set_xticklabels(STALE_BUCKETS, fontsize=7.5)
    ax.set_title("Stale quote: how far behind the index, and which way", color=INK, fontsize=10, loc="left")
    ax.set_xlabel("Rs per lot our quote is behind the index (direction relative to our side)", color=INK2, fontsize=8.5)
    ax = axes[1]
    bars(ax, Q[Q["feature"] == "combined_A"], "dec")
    ax.set_xticks(range(1, 11))
    ax.set_title(LABEL["combined_A"] + " (fixed before seeing results)", color=INK, fontsize=10, loc="left")
    ax.set_xlabel("decile of the score (1 = safest, 10 = most dangerous)", color=INK2, fontsize=8.5)
    axes[0].set_ylabel("Rs per lot per fill (spread + 60 s markout)", color=INK2, fontsize=9)
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.suptitle("Do our fills get worse when the danger signal is high? (development days, before costs)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    out = os.path.join(REPORTS, "toxicity_deciles.png")
    try:
        fig.savefig(out, facecolor=SURFACE)
    except OSError:
        out = out.replace(".png", "_new.png")             # the old picture is open in a viewer and locked
        fig.savefig(out, facecolor=SURFACE)
    print("Saved", out)


if __name__ == "__main__":
    main()
