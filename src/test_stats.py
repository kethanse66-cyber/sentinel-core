"""SENTINEL test-day statistics - is frozen D's win on the test days more than luck, and where does it sit vs development?

Inputs (already written by the pipeline, nothing is re-run):
  reports\\shadow\\shadow_results.csv   test days (after DEV_LAST_DAY): T0 and D net P&L per instrument-day
                                       (append-only log: a re-run supersedes earlier rows, so the LAST row per
                                       instrument/date/strategy is used; the number of superseded rows is printed)
  reports\\strategy_d_daily.csv         development days: the same two strategies (the reference)
Completeness fails closed: an instrument-day is used only if both T0 and D are present, the oldest end-of-day mark
age is known, finite, >= 0 and <= MAX_MARK_AGE_S; anything else is listed as 'incomplete or unknown'.
Per instrument (the tests) and pooled at DATE level (a summary: NIFTY and BANKNIFTY on one date share the market,
so their P&L differences are added per date and the date is the unit):
  1. Sign test   - paired daily difference D - T0; ties (|diff| <= TIE_RS) are excluded from n;
                   one-sided exact binomial p = P(wins >= k | n = wins + losses, 1/2). Evidence against 'D is no
                   better than T0' under independent days - not proof of an edge, and not of profitability.
  2. Magnitude   - pooled P&L difference in Rs (primary) and pooled loss cut 1 - sum(D) / sum(T0) (only while
                   T0's pooled P&L is negative), with a 95% bootstrap interval resampling DATES (both instruments of
                   a date stay together). Replicates with a non-negative T0 total are invalid for the ratio; their
                   share is reported and the interval is withheld if more than 5% are invalid.
  3. Reference   - test pooled cut inside the min-max range of development DAILY cuts. Descriptive only (a pooled
                   number vs a daily range), not a statistical validation. The development reference was printed
                   by shadow_daily.py before the first test day was replayed (Oct 16 report).
The per-instrument tests are related (same dates); no multiple-testing correction is claimed.
Output: E:\\sentinel\\reports\\test_stats.csv
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import binom
from replay import REPORTS, INST
from strategy_d import DEV_LAST_DAY, name_of

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2          # frozen D
MAX_MARK_AGE_S = 600
TIE_RS = 1.0
N_BOOT = 10000
SEED = 7
MAX_INVALID = 0.05


def sign_test(diff):
    w, l = int((diff > TIE_RS).sum()), int((diff < -TIE_RS).sum())
    n = w + l
    return w, l, len(diff) - n, (float(binom.sf(w - 1, n, 0.5)) if n else np.nan)


def cut_of(t0, d):
    return 1 - d / t0 if t0 < 0 else np.nan


def boot(by_date, rng):
    """by_date: DataFrame indexed by date with summed T0, D. Resample dates."""
    T0, D = by_date["T0"].values, by_date["D"].values
    idx = rng.integers(0, len(T0), (N_BOOT, len(T0)))
    t, d = T0[idx].sum(1), D[idx].sum(1)
    valid = t < 0
    inv = 1 - valid.mean()
    dif = np.percentile(d - t, [2.5, 97.5])
    if inv > MAX_INVALID or valid.sum() == 0:
        return (np.nan, np.nan), dif, inv
    return tuple(np.percentile(1 - d[valid] / t[valid], [2.5, 97.5])), dif, inv


def pct(x):
    return "N/A (T0 pooled P&L not negative)" if not np.isfinite(x) else f"{x:.0%}"


def main():
    R = pd.read_csv(os.path.join(REPORTS, "shadow", "shadow_results.csv"))
    R["date"] = pd.to_datetime(R["date"]).dt.strftime("%Y-%m-%d")
    R = R[(R["status"] == "ok") & (R["date"] > DEV_LAST_DAY) & R["strategy"].isin(["T0", "D"])]
    dup = int(R.duplicated(["inst", "date", "strategy"]).sum())
    R = R.drop_duplicates(["inst", "date", "strategy"], keep="last")
    print(f"shadow_results.csv: {dup} superseded rows (re-runs) ignored; test dates {sorted(R['date'].unique())}")
    R["age"] = pd.to_numeric(R["max_terminal_mark_age_s"], errors="coerce")
    R["net_marked"] = pd.to_numeric(R["net_marked"], errors="coerce")
    R["row_ok"] = np.isfinite(R["age"]) & (R["age"] >= 0) & (R["age"] <= MAX_MARK_AGE_S) & np.isfinite(R["net_marked"])
    T = R.pivot_table(index=["inst", "date"], columns="strategy", values="net_marked", aggfunc="first")
    a = R.groupby(["inst", "date"])["age"].max().reindex(T.index)
    both_ok = R.groupby(["inst", "date"]).apply(lambda g: set(g.loc[g["row_ok"], "strategy"]) >= {"T0", "D"})
    ok = both_ok.reindex(T.index).fillna(False).astype(bool)          # BOTH rows valid, else incomplete/unknown
    for (i, d) in T.index[~ok]:
        print(f"not used (incomplete or unknown log): {i} {d}  (last mark age {a.get((i, d))})")
    T = T[ok]

    V = pd.read_csv(os.path.join(REPORTS, "strategy_d_daily.csv"))
    V["date"] = pd.to_datetime(V["date"]).dt.strftime("%Y-%m-%d")
    dname, tname = name_of(STALE_RS, (STRESS_P, STRESS_W)), name_of(None, None)
    assert {dname, tname} <= set(V["setting"]), "frozen D / T0 settings not found in strategy_d_daily.csv"
    V = V[(V["date"] <= DEV_LAST_DAY) & V["setting"].isin([dname, tname])]
    assert not V.duplicated(["inst", "date", "setting"]).any(), "duplicate development rows"
    V = V.pivot_table(index=["inst", "date"], columns="setting", values="net_pnl").rename(columns={tname: "T0", dname: "D"})
    V = V[["T0", "D"]]
    V = V[np.isfinite(V["T0"]) & np.isfinite(V["D"])]                  # finite only (dropna keeps inf)
    assert not set(V.index.get_level_values(1)) & set(T.index.get_level_values(1)), "development and test dates overlap"

    rng = np.random.default_rng(SEED)
    rows = []
    insts = sorted(INST)                                               # expected universe, from the project config
    for i in insts:
        if i not in T.index.get_level_values(0):
            print(f"{i}: NO complete test days in shadow_results.csv")
    print("(only instrument-days present in shadow_results.csv are seen; a day missing from that file is not detected)")
    groups = [(i, T.xs(i, level=0), V.xs(i, level=0), "instrument-days") for i in insts
              if i in T.index.get_level_values(0) and i in V.index.get_level_values(0)]
    full_t = T[T.index.get_level_values(1).isin([d for d, g in T.groupby(level=1) if len(g) == len(insts)])]
    full_v = V[V.index.get_level_values(1).isin([d for d, g in V.groupby(level=1) if len(g) == len(insts)])]
    groups.append(("both (date level, dates complete for every instrument)", full_t.groupby(level=1).sum(),
                   full_v.groupby(level=1).sum(), "dates"))
    print(f"\nTEST days after {DEV_LAST_DAY} (frozen D, no tuning) vs DEVELOPMENT days (the reference). seed {SEED}\n")
    print(f"pooled: {full_t.index.get_level_values(1).nunique()} test dates complete for every instrument "
          f"({T.index.get_level_values(1).nunique()} test dates seen)")
    for name, t, v, unit in groups:
        if len(t) == 0:
            print(f"{name.upper()}: INCOMPLETE - no complete {unit}\n"); continue
        diff = t["D"] - t["T0"]
        w, l, ties, p = sign_test(diff)
        cut = cut_of(t["T0"].sum(), t["D"].sum())
        (lo, hi), (dlo, dhi), inv = boot(t, rng) if len(t) >= 2 else ((np.nan, np.nan), (np.nan, np.nan), np.nan)
        vd = v[v["T0"] < 0]
        dev_daily = 1 - vd["D"] / vd["T0"]
        dev_cut = cut_of(v["T0"].sum(), v["D"].sum())
        dmin, dmax = dev_daily.min(), dev_daily.max()
        inside = bool(np.isfinite(cut) and dmin <= cut <= dmax)
        dw, dl, dt, _ = sign_test(v["D"] - v["T0"])
        rows.append({"group": name, "unit": unit, "n": len(t), "wins": w, "losses": l, "ties": ties,
                     "sign_test_p_one_sided": p, "pooled_diff_rs": diff.sum(), "boot95_diff_lo": dlo, "boot95_diff_hi": dhi,
                     "mean_daily_diff_rs": diff.mean(), "median_daily_diff_rs": diff.median(),
                     "test_loss_cut": cut, "boot95_cut_lo": lo, "boot95_cut_hi": hi, "boot_invalid_share": inv,
                     "dev_n": len(v), "dev_wins": dw, "dev_losses": dl, "dev_ties": dt,
                     "tie_rs": TIE_RS, "n_boot": N_BOOT, "dev_loss_cut": dev_cut,
                     "dev_daily_cut_min": dmin, "dev_daily_cut_max": dmax, "dev_daily_cut_n": len(vd),
                     "test_pooled_cut_inside_dev_daily_min_max": inside,
                     "test_mean_net_D": t["D"].mean(), "test_mean_net_T0": t["T0"].mean(), "seed": SEED})
        ci = f"[{lo:.0%} to {hi:.0%}]" if np.isfinite(lo) else f"[interval withheld: {inv:.0%} invalid replicates]"
        print(f"{name.upper()}  ({len(t)} {unit})")
        print(f"  sign test: D above T0 {w}, below {l}, ties {ties}  ->  one-sided p = {p:.4f}")
        print(f"  pooled D - T0 = {diff.sum() / 1e5:+,.1f}L  [95%: {dlo / 1e5:+,.1f}L to {dhi / 1e5:+,.1f}L];  "
              f"loss cut {pct(cut)} {ci}")
        print(f"  development: {dw} above / {dl} below / {dt} ties over {len(v)} {unit}; pooled cut {pct(dev_cut)}; "
              f"daily loss-cut range on T0-loss days ({len(vd)}) {dmin:.0%} to {dmax:.0%}  ->  test cut "
              f"{'inside' if inside else 'OUTSIDE'} that range (descriptive)")
        print(f"  mean net per {unit[:-1]}: D {t['D'].mean() / 1e5:+,.1f}L, T0 {t['T0'].mean() / 1e5:+,.1f}L"
              f"  ({'both negative: D loses less, it does not make money' if t['D'].mean() < 0 and t['T0'].mean() < 0 else 'check signs'})\n")
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "test_stats.csv"), index=False)
    print("Days are treated as independent; few test days = little data. Live shadow days (from Oct 26) are added Oct 30.")
    print(f"Saved {os.path.join(REPORTS, 'test_stats.csv')}")


if __name__ == "__main__":
    main()
