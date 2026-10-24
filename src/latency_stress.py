"""SENTINEL latency stress test - does frozen D still beat T0 if its defences react LATE?

Every result so far assumes the two rules act instantly: the signal seen at second t changes the quote at t.
Here the signals are delayed by k seconds: the pull / widen decision used at second t is the one computed from
information at t - k (the first k seconds of the day have no decision yet -> no pull, no widening).
Quote prices and the queue are unchanged, so this isolates the DEFENCES' reaction delay (signal latency).
k in {0, 1, 2, 5} s. k = 0 must reproduce shadow_daily.py's D exactly (regression check, asserted per option).
Score per instrument-day: net P&L marked at the last mid after member costs (as shadow_daily.py), and the loss
cut vs T0 = 1 - D / T0 (only while T0's pooled P&L is a loss), plus the raw differences in Rs. Development and
test days are reported separately. Incomplete days are detected, not hard-coded: if any option's last quote is
more than MAX_MARK_AGE_S old at 15:25 (logger died), the day is flagged 'partial', kept in the daily CSV and left
out of the summary. Day eligibility is the same as shadow_daily.py (so the k = 0 parity check is like-for-like).
Parity: T0 and D+0s net P&L must equal shadow_results.csv (shadow_daily.py) for every test day it has reported.
Caveat: this is signal latency inside the replay; it does not model cancel/ack latency or queue loss on re-quote.
Frozen D, no tuning: this only measures it.
Output: E:\\sentinel\\reports\\latency_stress_daily.csv, latency_stress.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import run_d, DEV_LAST_DAY

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2          # frozen D
DELAYS = (0, 1, 2, 5)
MAX_MARK_AGE_S = 600                                # a final quote older than this = incomplete log


def late(x, k, fill):
    """x delayed by k seconds: y[t] = x[t - k], first k seconds = fill."""
    if k == 0:
        return x
    y = np.empty_like(x); y[:k] = fill; y[k:] = x[:-k]
    return y


def run_day(inst, ds):
    root = os.path.join(BASE, INST[inst])
    tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
    tm["date"] = tm["date"].astype(str).str[:10]
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
    d = os.path.join(root, f"date={ds}")
    if opts.empty or not os.path.exists(feat) or not glob.glob(os.path.join(d, "*.parquet")):
        return None
    F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"])
    assert not F.duplicated(["token", "t"]).any(), f"{inst} {ds}: duplicate (token, t) rows in features"
    if F["p_stressed"].notna().mean() < 0.5:                      # same eligibility rule as shadow_daily.py
        print(f"  {inst} {ds}: p_stressed mostly missing - skipped (as in shadow_daily.py)")
        return None
    lot = LOT[inst]
    grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
    n = len(grid)
    flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
    assert F["t"].min() >= 0 and F["t"].max() < n, f"{inst} {ds}: feature t outside the day grid"
    Fg = dict(tuple(F.groupby("token")))
    mark_age = 0
    acc = {s: [0.0, 0] for s in ["T0"] + [f"D+{k}s" for k in DELAYS]}       # net, fills
    for tok, a in per.items():
        valid = np.flatnonzero(~np.isnan(a["mid"]))
        if valid.size == 0:
            continue
        mark = a["mid"][valid[-1]]
        mark_age = max(mark_age, (n - 1 - valid[-1]) + int(a["age"][valid[-1]]))   # as shadow_daily.py
        if tok in Fg:
            g = Fg[tok].set_index("t")
            lag = g["stale_lag"].reindex(range(n)).values * lot
            ps = g["p_stressed"].reindex(range(n)).values
        else:
            lag = np.full(n, np.nan); ps = np.full(n, np.nan)
        lag0, ps0 = np.nan_to_num(lag, nan=0.0), np.nan_to_num(ps, nan=0.0)
        pb, pa = lag0 <= -STALE_RS, lag0 >= STALE_RS
        wd = np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64)
        args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
        z = np.zeros(n, np.bool_)
        runs = {"T0": (z, z, np.zeros(n, np.int64))}
        for k in DELAYS:
            runs[f"D+{k}s"] = (late(pb, k, False), late(pa, k, False), late(wd, k, 0))
        out = {}
        for s, (b, aa, w) in runs.items():
            ft, fs, fp, q, cash = run_d(*args, b, aa, w)
            c = fill_costs(fp, fs, lot, "member")["total"].sum() if len(ft) else 0.0
            acc[s][0] += (cash + q * mark) * lot - c; acc[s][1] += len(ft)
            out[s] = (ft, fs, fp)
        ref = out["D+0s"]                                  # regression: k = 0 is exactly the frozen D
        y = run_d(*args, pb, pa, wd)
        assert np.array_equal(ref[0], y[0]) and np.array_equal(ref[1], y[1]) and np.allclose(ref[2], y[2])
    rows = []
    partial = mark_age > MAX_MARK_AGE_S
    period = "test" if ds > DEV_LAST_DAY else "development"
    for s, (net, nf) in acc.items():
        rows.append({"inst": inst, "date": ds, "period": period, "strategy": s, "net": net, "fills": nf,
                     "partial_day": partial, "max_terminal_mark_age_s": mark_age})
    t0net = acc["T0"][0]
    print(f"  {inst} {ds} ({period})  T0 {t0net / 1e5:8.1f}L  " + "  ".join(
        f"{s} {1 - acc[s][0] / t0net:5.0%}" for s in acc if s != "T0")
          + (f"   [PARTIAL DAY - last quote {mark_age} s old, not in summary]" if partial else ""))
    return rows


def main():
    t0 = time.time()
    rows = []
    for inst, sub in INST.items():
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE:
                continue
            r = run_day(inst, ds)
            if r:
                rows += r
    if not rows:
        print("no eligible days"); return
    D = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    D.to_csv(os.path.join(REPORTS, "latency_stress_daily.csv"), index=False)
    # parity with shadow_daily.py (test days it has reported)
    ref_p = os.path.join(REPORTS, "shadow", "shadow_results.csv")
    if os.path.exists(ref_p):
        R = pd.read_csv(ref_p)
        R = R[R["status"] == "ok"].drop_duplicates(["inst", "date", "strategy"], keep="last")[
            ["inst", "date", "strategy", "net_marked", "fills"]]
        mine = D[(D["period"] == "test") & D["strategy"].isin(["T0", "D+0s"])]
        m = mine.assign(strategy=mine["strategy"].replace({"D+0s": "D"})).merge(
            R, on=["inst", "date", "strategy"], how="left", indicator=True)
        miss = m[m["_merge"] == "left_only"]; m = m[m["_merge"] == "both"]
        bad = m[~np.isclose(m["net"], m["net_marked"], rtol=1e-9, atol=1.0) | (m["fills_x"] != m["fills_y"])]
        print(f"\nparity with shadow_daily.py (test days): {len(m)} rows compared, {len(bad)} differ, "
              f"{len(miss)} without a reference row" + ("" if miss.empty else ": " + ", ".join(
                  f"{i} {d} {s_}" for i, d, s_ in zip(miss["inst"], miss["date"], miss["strategy"]))))
        assert len(m) > 0, "parity NOT verified: no test-day rows matched shadow_results.csv"
        assert bad.empty, bad[["inst", "date", "strategy", "net", "net_marked", "fills_x", "fills_y"]]
    else:
        print("\nparity with shadow_daily.py: shadow_results.csv not found - NOT checked")
    excl = D[D["partial_day"]].drop_duplicates(["inst", "date"])
    if len(excl):
        print("left out of the summary (incomplete log): " + ", ".join(f"{i} {d}" for i, d in zip(excl["inst"], excl["date"])))
    P = D[~D["partial_day"]].pivot_table(index=["inst", "period", "date"], columns="strategy", values="net")
    summ = []
    print("\nloss cut vs T0 = 1 - D / T0 on pooled P&L (shown only while T0 loses); (x/n) = days with net P&L above T0")
    for (inst, period), g in P.groupby(level=[0, 1]):
        line = f"  {inst:9s} {period:11s} ({len(g):2d} days):"
        for k in DELAYS:
            s = f"D+{k}s"
            nT0, nD0, nk = g["T0"].sum(), g["D+0s"].sum(), g[s].sum()
            cut = 1 - nk / nT0 if nT0 < 0 else np.nan
            better = int((g[s] > g["T0"]).sum()); dd = g[s] - g["T0"]
            summ.append({"inst": inst, "period": period, "delay_s": k, "days": len(g),
                         "net_T0": nT0, "net_D0": nD0, "net_Dk": nk, "delta_vs_T0": nk - nT0,
                         "delta_vs_D0": nk - nD0, "loss_cut_vs_T0": cut,
                         "days_net_pnl_above_T0": better, "median_daily_delta_vs_T0": dd.median(),
                         "min_daily_delta_vs_T0": dd.min(), "max_daily_delta_vs_T0": dd.max(),
                         "net_per_day": g[s].mean()})
            line += f"   +{k}s cut {cut:4.0%} ({better}/{len(g)}, {(nk - nD0) / 1e5:+.1f}L vs instant)"
        print(line)
    pd.DataFrame(summ).to_csv(os.path.join(REPORTS, "latency_stress.csv"), index=False)
    print(f"\nSaved latency_stress_daily.csv, latency_stress.csv to {REPORTS}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
