"""Red team part 1: how bad are the worst real windows? This is the target for the sniper.

On dev days, replay T0 (proportional queue) on every option and take the 1 s markout of each fill,
(mid 1 s later - mid before the fill) x side x lot. Cut days into 15-minute windows, keep windows with
enough fills, and take the worst 10% by markout per fill. Two targets come out:
  target_markout  pooled markout per fill in those windows
  target_rate     fills per fresh-book option-minute in those windows
Only fills before 15:10, in full windows, with a fresh book at t-1 and t+1 count; exposure uses the same
rule. The dev days are split in time: the first half sets the target, the second half is a check.
A bad markout is a proxy: jumps and volatility cause them too, so this is the worst outcome we saw, not
proof of informed traders.

Writes reports/redteam_windows.csv, redteam_target.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from robustness_d import run_ds
from strategy_d import DEV_LAST_DAY

WIN_S = 900          # 15-minute windows
MIN_FILLS = 10       # ignore windows with too few fills (their average is noise)
WORST_Q = 0.10       # worst 10% of windows (exact count, ties broken by time order)
N_BOOT = 500         # day-block bootstrap draws for the uncertainty of the targets
MIN_DAYS = 3         # each part needs at least this many days per instrument
H = 1                # markout horizon in seconds
SCEN_PROP = 1        # proportional queue scenario


def valid_fresh(a):
    """Book usable at second t: finite, bid > 0, ask > bid (not crossed), updated within MAX_QUOTE_AGE_S."""
    bb, ba = a["bb"], a["ba"]
    with np.errstate(invalid="ignore"):
        return np.isfinite(a["mid"]) & np.isfinite(bb) & np.isfinite(ba) & (bb > 0) & (ba > bb) & (a["age"] <= MAX_QUOTE_AGE_S)


def dev_days():
    out = []
    for inst, sub in INST.items():
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            if ds <= DEV_LAST_DAY and (inst, ds) not in EXCLUDE:
                out.append((inst, ds, d))
    return out


def day_windows(inst, ds, d, tm):
    lot = LOT[inst]
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    if opts.empty:
        return []
    grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
    n = len(grid)
    nw = (n + WIN_S - 1) // WIN_S
    flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
    fills = np.zeros(nw); mk = np.zeros(nw); expo = np.zeros(nw); all_fills = np.zeros(nw); dropped = np.zeros(nw)
    z = np.zeros(n, np.bool_); w0 = np.zeros(n, np.int64)
    for tok, a in per.items():
        mid = a["mid"]; age = a["age"]
        fresh = valid_fresh(a)
        if not fresh.any():
            continue
        ex = fresh.copy(); ex[flat_from:] = False
        expo += np.bincount(np.flatnonzero(ex) // WIN_S, minlength=nw)              # fresh-book option-seconds
        ft, fs, fp, q, cash = run_ds(mid, a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                     a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S,
                                     z, z, w0, SCEN_PROP)
        if len(ft) == 0:
            continue
        all_fills += np.bincount(ft // WIN_S, minlength=nw)
        fi = np.minimum(ft + H, n - 1)
        good = (ft >= 1) & (ft + H < n) & (ft < flat_from) & fresh[np.maximum(ft - 1, 0)] & fresh[fi]   # same cohort as exposure                 # both books fresh, full horizon
        dropped += np.bincount(ft[~good] // WIN_S, minlength=nw)
        m = (mid[fi] - mid[ft - 1]) * fs * lot
        w = ft[good] // WIN_S
        fills += np.bincount(w, minlength=nw)
        mk += np.bincount(w, weights=m[good], minlength=nw)
    rows = []
    for i in range(nw):
        rows.append({"inst": inst, "date": ds, "window": i,
                     "start": (grid[0] + pd.Timedelta(seconds=i * WIN_S)).strftime("%H:%M"),
                     "fills": int(fills[i]), "fills_all": int(all_fills[i]), "fills_dropped": int(dropped[i]),
                     "markout_sum": mk[i], "fresh_book_exposure_min": expo[i] / 60,
                     "window_seconds": min(WIN_S, n - i * WIN_S)})
    return rows


def _target(g):
    g = g.assign(mk_per_fill=g["markout_sum"] / g["fills"])
    k = max(int(round(WORST_Q * len(g))), 1)
    worst = g.sort_values(["mk_per_fill", "date", "window"]).head(k)    # exactly k windows, deterministic ties
    return (worst["markout_sum"].sum() / worst["fills"].sum(),
            worst["fills"].sum() / worst["fresh_book_exposure_min"].sum(), worst, k, g)


def targets(W, label, rng):
    out = []
    for inst in INST:
        Wi = W[W["inst"] == inst]
        g = Wi[(Wi["fills"] >= MIN_FILLS) & (Wi["window_seconds"] == WIN_S)].copy()
        ndays = Wi["date"].nunique()
        base = {"inst": inst, "part": label, "days": ndays, "windows": len(g),
                "first_day": Wi["date"].min() if ndays else "", "last_day": Wi["date"].max() if ndays else "",
                "partial_windows_dropped": int((Wi["window_seconds"] < WIN_S).sum())}
        if ndays < MIN_DAYS or len(g) < 10:
            out.append({**base, "status": f"TOO FEW (days={ndays}, windows={len(g)})"})
            continue
        tm, tr, worst, k, g = _target(g)
        days = g["date"].unique(); byday = dict(tuple(g.groupby("date")))
        bm, br = [], []
        for _ in range(N_BOOT):                               # resample whole days (windows in a day move together)
            gb = pd.concat([byday[d] for d in rng.choice(days, len(days))], ignore_index=True)
            m, r, *_ = _target(gb); bm.append(m); br.append(r)
        out.append({**base, "status": "ok", "worst_windows": k, "worst_pct": k / len(g) * 100,
                    "fills_all_dataset": int(Wi["fills_all"].sum()),
                    "fills_all_in_eligible_windows": int(g["fills_all"].sum()),
                    "fills_used_in_eligible_windows": int(g["fills"].sum()),
                    "fills_dropped_in_eligible_windows": int(g["fills_dropped"].sum()),
                    "all_markout": g["markout_sum"].sum() / g["fills"].sum(),
                    "median_window_markout": g["mk_per_fill"].median(),
                    "target_markout": tm, "target_markout_lo": np.percentile(bm, 5), "target_markout_hi": np.percentile(bm, 95),
                    "worst_fills": int(worst["fills"].sum()), "worst_fresh_book_min": worst["fresh_book_exposure_min"].sum(),
                    "all_rate": g["fills"].sum() / g["fresh_book_exposure_min"].sum(),
                    "target_rate": tr, "target_rate_lo": np.percentile(br, 5), "target_rate_hi": np.percentile(br, 95)})
    return out


def main():
    t0 = time.time()
    days = dev_days()
    if not days:
        raise SystemExit("no development days found")
    rows = []
    for inst in INST:
        tm = pd.read_parquet(os.path.join(BASE, INST[inst], "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for i, (ins, ds, d) in enumerate([x for x in days if x[0] == inst]):
            rows += day_windows(ins, ds, d, tm)
            print(f"{ins:9s} {ds}  ({time.time() - t0:4.0f}s)")
    W = pd.DataFrame(rows)
    all_dates = sorted(W["date"].unique())
    split = all_dates[len(all_dates) // 2]                 # first half = calibration, second half = check
    W["part"] = np.where(W["date"] < split, "calibration", "check")
    for (inst, part), g in W.groupby(["inst", "part"]):
        print(f"  {inst:9s} {part:11s} days={g['date'].nunique():3d} ({g['date'].min()} to {g['date'].max()})  "
              f"windows={len(g):4d}")
    os.makedirs(REPORTS, exist_ok=True)
    W.to_csv(os.path.join(REPORTS, "redteam_windows.csv"), index=False)
    rng = np.random.default_rng(0)
    T = pd.DataFrame(targets(W[W["part"] == "calibration"], "calibration", rng) +
                     targets(W[W["part"] == "check"], "check", rng))
    T.to_csv(os.path.join(REPORTS, "redteam_target.csv"), index=False)
    print(f"\nRED TEAM TARGET (T0 fills, +{H} s markout, Rs per lot; worst {WORST_Q:.0%} of 15-min windows "
          f"with >= {MIN_FILLS} fills)")
    print(f"calibration = dev days before {split}; check = {split} to {DEV_LAST_DAY}. Test days not read.")
    print(f"{'inst':9s} {'part':11s} {'days':>4s} {'win':>4s} {'used/all fills':>15s} {'all mk':>7s} {'median':>7s} "
          f"{'WORST mk [90% CI]':>24s} {'all rate':>8s} {'WORST rate [90% CI]':>26s}")
    for _, r in T.iterrows():
        if r.status != "ok":
            print(f"{r.inst:9s} {r.part:11s} {r.status}")
            continue
        print(f"{r.inst:9s} {r.part:11s} {r.days:4.0f} {r.windows:4.0f} "
              f"{r.fills_used_in_eligible_windows:7.0f}/{r.fills_all_in_eligible_windows:<7.0f} "
              f"{r.all_markout:+7.2f} {r.median_window_markout:+7.2f} "
              f"{r.target_markout:+8.2f} [{r.target_markout_lo:+7.2f},{r.target_markout_hi:+7.2f}] "
              f"{r.all_rate:8.4f} {r.target_rate:8.4f} [{r.target_rate_lo:.4f},{r.target_rate_hi:.4f}]")
    for inst in INST:
        c = T[(T["inst"] == inst) & (T["status"] == "ok")].set_index("part")
        if {"calibration", "check"} <= set(c.index):
            print(f"{inst:9s} check - calibration: markout {c.loc['check', 'target_markout'] - c.loc['calibration', 'target_markout']:+.2f}"
                  f"  rate {c.loc['check', 'target_rate'] - c.loc['calibration', 'target_rate']:+.4f}  (report only, never re-tune)")
    print("\nrate = valid-markout fills per fresh-book option-minute (pooled). CI = day-block bootstrap. The sniper is tuned to the CALIBRATION 'WORST' numbers.")
    print("If 'check' WORST is close to calibration WORST, the target is stable over time.")
    print("Saved", os.path.join(REPORTS, "redteam_target.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
