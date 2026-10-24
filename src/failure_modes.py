"""SENTINEL failure modes - where does the FROZEN strategy D still lose, and did its defences fire?

For every logged day (development <= Oct 15, test from Oct 16 - reported separately), replay D exactly as
shadow_daily.py does (frozen rules, proportional queue, member costs). Then:
  1. Score every fill: (mid 60 s later - fill price) x side x lot - costs  (= spread + 60 s markout - costs, Rs).
     Fills with no mid exactly 60 s later (end of day) are excluded and counted, never marked earlier.
  2. Add up fills per clock minute (whole instrument, all options) -> minute P&L.
  3. Worst 5% of minutes that had fills, per instrument and period = the failure minutes.
  4. Compare failure minutes with all other minutes:
       when      - time-of-day bucket (open 09:20-09:45, morning, midday, after 14:00, flatten 15:10+)
       what      - index move in that minute (|sum of 1 s log returns|, bp), fills per minute, one-sidedness
                   (|buys - sells| / fills: 1 = every fill on the same side = a sweep)
       defences  - share of the minute with the stress widening on; signal coverage (option-seconds with a known
                   stale_lag); pull share among KNOWN option-seconds (unknown cannot pull)
  Index move uses spot_ret_1s, already in bp (toxicity_features: log return x 1e4); minutes with missing 1 s
  returns are reported (index_ret_coverage), and the jump threshold uses minutes with >= 90% coverage only.
  5. For every LOSING fill inside a failure minute, why D did not stop it:
       signal unknown      - stale_lag was missing when the quote was set (index or book too old, no delta)
       rule silent         - stale_lag known but under Rs 10 per lot, so no pull
       rule said safe      - stale_lag (>= Rs 10) said OUR side was the safe one: we bought while it said 'option
                             should rise' (so only the ask was pulled), or sold while it said 'should fall'
       SHOULD HAVE PULLED  - stale_lag (>= Rs 10) said our side was the threatened one, yet we filled: must be 0;
                             any count is a timing / implementation mismatch to investigate
     and whether the stress widening was on, and whether the minute was an index jump (top 5% |move|).
Nothing here changes D; it only describes it. Test-day numbers are the honest ones.
The pull / widen arrays are built exactly as shadow_daily.py builds frozen D (unknown signal -> no pull / no
widening), and the decision second is ft - 1 because run_d records a fill at s = t + 1 for a quote set at t.
'Worst 5%' is a descriptive selection of failure clusters (minutes are not independent), not a statistical test.
Output: E:\\sentinel\\reports\\failure_minutes.csv, failure_modes.csv, failure_why.csv, failure_mismatch.csv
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
H = 60                                             # markout horizon, s
WORST_Q = 0.05
JUMP_Q = 0.95
BUCKETS = [("09:20", "open 09:20-09:45"), ("09:45", "morning 09:45-12:00"), ("12:00", "midday 12:00-14:00"),
           ("14:00", "afternoon 14:00-15:10"), ("15:10", "flatten 15:10-15:25")]


def bucket(minute_of_grid):
    hm = (pd.Timestamp("2000-01-01 09:20") + pd.Timedelta(minutes=int(minute_of_grid))).strftime("%H:%M")
    lab = BUCKETS[0][1]
    for start, name in BUCKETS:
        if hm >= start:
            lab = name
    return hm, lab


def run_day(inst, ds):
    root = os.path.join(BASE, INST[inst])
    tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
    tm["date"] = tm["date"].astype(str).str[:10]
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
    d = os.path.join(root, f"date={ds}")
    if opts.empty or not os.path.exists(feat) or not glob.glob(os.path.join(d, "*.parquet")):
        return None, None
    F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed", "spot_ret_1s"])
    assert not F.duplicated(["token", "t"]).any(), f"{inst} {ds}: duplicate (token, t) rows in features"
    if F["p_stressed"].notna().mean() < 0.5:
        print(f"  {inst} {ds}: p_stressed mostly missing - run regime_hmm.py first; skipped")
        return None, None
    lot = LOT[inst]
    grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
    n = len(grid); nmin = (n + 59) // 60
    flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
    # instrument-wide per second: index return and p_stressed (same for every option; take the first non-NaN)
    sec = F.groupby("t")[["spot_ret_1s", "p_stressed"]].first().reindex(range(n))
    r1 = sec["spot_ret_1s"].values; ps_all = sec["p_stressed"].values
    mi = np.arange(n) // 60
    assert F["t"].min() >= 0 and F["t"].max() < n, f"{inst} {ds}: feature t outside the day grid"
    idx_move = np.abs(np.bincount(mi, np.nan_to_num(r1), nmin))           # bp
    ret_cov = np.bincount(mi, np.isfinite(r1), nmin) / np.bincount(mi, None, nmin)
    widen_share = np.bincount(mi, np.nan_to_num(ps_all) >= STRESS_P, nmin) / np.bincount(mi, None, nmin)
    ps_mean = pd.Series(ps_all).groupby(mi).mean().reindex(range(nmin)).values
    reg_cov = np.bincount(mi, np.isfinite(ps_all), nmin) / np.bincount(mi, None, nmin)   # unknown p -> no widening
    live_s = np.zeros(nmin); pull_s = np.zeros(nmin); known_s = np.zeros(nmin)
    no_feat = 0
    Fg = dict(tuple(F.groupby("token")))
    rows = []
    for tok, a in per.items():
        if not np.isfinite(a["mid"]).any():
            continue
        if tok in Fg:
            g = Fg[tok].set_index("t")
            lag = g["stale_lag"].reindex(range(n)).values * lot
            ps = g["p_stressed"].reindex(range(n)).values
        else:
            lag = np.full(n, np.nan); ps = np.full(n, np.nan); no_feat += 1
        lag0, ps0 = np.nan_to_num(lag, nan=0.0), np.nan_to_num(ps, nan=0.0)
        pb, pa = lag0 <= -STALE_RS, lag0 >= STALE_RS
        wd = np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64)
        live = np.isfinite(a["mid"]) & (a["age"] <= MAX_QUOTE_AGE_S)
        live_s += np.bincount(mi, live, nmin); pull_s += np.bincount(mi, live & (pb | pa), nmin)
        known_s += np.bincount(mi, live & np.isfinite(lag), nmin)
        ft, fs, fp, q, cash = run_d(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                    a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S,
                                    pb, pa, wd)
        if not len(ft):
            continue
        fut = np.where(ft + H < n, a["mid"][np.minimum(ft + H, n - 1)], np.nan)   # no shortened horizon
        c = fill_costs(fp, fs, lot, "member")["total"]
        dec = ft - 1                                                # second the quote was set (run_d convention)
        rows.append(pd.DataFrame({"tok": tok, "t": ft, "minute": ft // 60, "side": fs, "px": fp,
                                  "pnl": (fut - fp) * fs * lot - c, "lag": lag[dec], "ps": ps[dec],
                                  "widened": wd[dec] > 0}))
    if not rows:
        return None, None
    fills = pd.concat(rows, ignore_index=True)
    dropped = int(fills["pnl"].isna().sum())
    fills = fills.dropna(subset=["pnl"])
    period = "test" if ds > DEV_LAST_DAY else "development"
    fills["inst"], fills["date"], fills["period"] = inst, ds, period
    m = fills.groupby("minute").agg(fills=("pnl", "size"), net=("pnl", "sum"), buys=("side", lambda s: (s > 0).sum()))
    m = m.reindex(range(nmin))
    M = pd.DataFrame({"inst": inst, "date": ds, "period": period, "minute": range(nmin),
                      "fills": m["fills"].fillna(0).astype(int).values, "net": m["net"].fillna(0.0).values,
                      "buys": m["buys"].fillna(0).astype(int).values, "index_move_bp": idx_move,
                      "p_stressed": ps_mean, "widen_share": widen_share,
                      "index_ret_coverage": ret_cov, "regime_known_share": reg_cov,
                      "signal_known_share": np.where(live_s > 0, known_s / np.maximum(live_s, 1), np.nan),
                      "pull_share_known": np.where(known_s > 0, pull_s / np.maximum(known_s, 1), np.nan)})
    M["one_sided"] = np.where(M["fills"] > 0, np.abs(2 * M["buys"] - M["fills"]) / M["fills"].clip(lower=1), np.nan)
    hb = [bucket(x) for x in M["minute"]]
    M["clock"] = [h for h, _ in hb]; M["when"] = [b for _, b in hb]
    print(f"  {inst} {ds} ({period}): {len(fills):,} fills, net Rs {fills['pnl'].sum():,.0f}"
          + f", {dropped} fills without a 60 s mark excluded" + (f", {no_feat} options without features" if no_feat else ""))
    M["fills_no_mark"] = 0
    M.loc[0, "fills_no_mark"] = dropped
    return M, fills


def why(fl, jump_set):
    """Reason the frozen rules did not block a losing fill (one reason per fill)."""
    lag = fl["lag"].values; side = fl["side"].values
    r = np.where(~np.isfinite(lag), "signal unknown",
                 np.where(np.abs(lag) < STALE_RS, "rule silent (|stale_lag| < Rs 10)",
                          np.where(np.sign(lag) == side, "rule said our side was safe",
                                   "SHOULD HAVE PULLED (mismatch)")))
    key = list(zip(fl["date"], fl["minute"]))
    return pd.DataFrame({"reason": r, "widened": fl["widened"].values,
                         "index_jump": [k in jump_set for k in key], "pnl": fl["pnl"].values})


def main():
    t0 = time.time()
    allM, allF = [], []
    for inst, sub in INST.items():
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE:
                continue
            M, Fl = run_day(inst, ds)
            if M is not None:
                allM.append(M); allF.append(Fl)
    if not allM:
        print("no eligible days (need clean data, token map and features with p_stressed)")
        return
    M = pd.concat(allM, ignore_index=True); Fl = pd.concat(allF, ignore_index=True)
    print(f"\ncutoff: development <= {DEV_LAST_DAY} < test")
    for per_, g in M.groupby("period"):
        print(f"  {per_}: {g['date'].nunique()} dates, {int(g['fills'].sum()):,} scored fills, "
              f"{int(g['fills_no_mark'].sum()):,} without a 60 s mark")
    summ, whys = [], []
    for (inst, period), g in M.groupby(["inst", "period"]):
        act = g[g["fills"] > 0].sort_values(["net", "date", "minute"])
        if len(act) < 20:
            print(f"{inst} {period}: only {len(act)} active minutes - skipped")
            continue
        k = max(1, int(round(WORST_Q * len(act))))
        worst = act.iloc[:k]; rest = act.iloc[k:]
        M.loc[worst.index, "worst"] = True
        jump_cut = g.loc[g["index_ret_coverage"] >= 0.9, "index_move_bp"].quantile(JUMP_Q)
        jm = (g["index_move_bp"] >= jump_cut) & (g["index_ret_coverage"] >= 0.9)      # same population as the cut
        jumps = set(zip(g.loc[jm, "date"], g.loc[jm, "minute"]))
        total = act["net"].sum()
        for lab, x in (("worst 5%", worst), ("other minutes", rest)):
            row = {"inst": inst, "period": period, "group": lab, "days": g["date"].nunique(), "minutes": len(x),
                   "net_total": x["net"].sum(), "share_of_day_pnl": x["net"].sum() / total if total else np.nan,
                   "share_of_losing_minutes_loss": x.loc[x["net"] < 0, "net"].sum() / act.loc[act["net"] < 0, "net"].sum(),
                   "net_per_fill": x["net"].sum() / max(x["fills"].sum(), 1), "fills_per_min": x["fills"].mean(),
                   "index_move_bp_median": x["index_move_bp"].median(),
                   "index_jump_share": ((x["index_move_bp"] >= jump_cut) & (x["index_ret_coverage"] >= 0.9)).mean(),
                   "p_stressed_mean": x["p_stressed"].mean(), "widen_on_share": x["widen_share"].mean(),
                   "index_ret_coverage": x["index_ret_coverage"].mean(), "jump_cut_bp": jump_cut,
                   "regime_known_share": x["regime_known_share"].mean(),
                   "signal_known_share": x["signal_known_share"].mean(),
                   "pull_share_known": x["pull_share_known"].mean(), "one_sided_mean": x["one_sided"].mean()}
            for _, b in BUCKETS:
                row[f"when: {b}"] = (x["when"] == b).mean()
            summ.append(row)
        key = set(zip(worst["date"], worst["minute"]))
        fx = Fl[(Fl["inst"] == inst) & (Fl["period"] == period)]
        fx = fx[np.array([kk in key for kk in zip(fx["date"], fx["minute"])], bool) & (fx["pnl"] < 0).values]
        w = why(fx, jumps)
        for (reason, wid, jmp), h in w.groupby(["reason", "widened", "index_jump"]):
            whys.append({"inst": inst, "period": period, "reason": reason, "widen_on": wid, "index_jump": jmp,
                         "losing_fills": len(h), "loss": h["pnl"].sum(), "loss_share": h["pnl"].sum() / w["pnl"].sum()})
    # mismatch audit: every fill on a side the frozen rule should have pulled at its decision second (must be none)
    os.makedirs(REPORTS, exist_ok=True)
    lg = Fl["lag"].values
    bad = Fl[np.isfinite(lg) & (np.abs(lg) >= STALE_RS) & (np.sign(lg) != Fl["side"].values)]
    bad.to_csv(os.path.join(REPORTS, "failure_mismatch.csv"), index=False)
    print(f"mismatch audit: {len(bad)} fills on a side D should have pulled"
          + ("" if bad.empty else " - SEE failure_mismatch.csv BEFORE READING ANYTHING ELSE"))
    M["worst"] = M.get("worst", False)
    M["worst"] = M["worst"].fillna(False).astype(bool)
    S = pd.DataFrame(summ)
    W = pd.DataFrame(whys, columns=["inst", "period", "reason", "widen_on", "index_jump", "losing_fills", "loss",
                                    "loss_share"])
    if S.empty:
        print("no group had enough active minutes")
        return
    M.to_csv(os.path.join(REPORTS, "failure_minutes.csv"), index=False)
    S.to_csv(os.path.join(REPORTS, "failure_modes.csv"), index=False)
    W.to_csv(os.path.join(REPORTS, "failure_why.csv"), index=False)

    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
    for (inst, period), g in S.groupby(["inst", "period"]):
        gl = g.set_index("group")
        if not {"worst 5%", "other minutes"} <= set(gl.index):
            print(f"{inst} {period}: missing a comparison group - skipped"); continue
        w, o = gl.loc["worst 5%"], gl.loc["other minutes"]
        print(f"\n=== {inst.upper()} {period} ({int(w['days'])} days) ===")
        print(f"worst 5% of minutes ({int(w['minutes'])}) = {w['share_of_losing_minutes_loss']:.0%} of the loss of all "
              f"losing minutes, {w['share_of_day_pnl']:.0%} of net P&L  "
              f"(Rs {w['net_total']:,.0f}); per fill {w['net_per_fill']:.1f} vs {o['net_per_fill']:.1f} elsewhere")
        print(f"index move median {w['index_move_bp_median']:.1f} bp vs {o['index_move_bp_median']:.1f};  "
              f"jump minutes {w['index_jump_share']:.0%} vs {o['index_jump_share']:.0%};  "
              f"fills/min {w['fills_per_min']:.0f} vs {o['fills_per_min']:.0f};  one-sided {w['one_sided_mean']:.2f} vs {o['one_sided_mean']:.2f}")
        print(f"defences: widen on {w['widen_on_share']:.0%} vs {o['widen_on_share']:.0%} "
              f"(regime known {w['regime_known_share']:.0%} vs {o['regime_known_share']:.0%});  "
              f"signal known {w['signal_known_share']:.0%} vs {o['signal_known_share']:.0%};  "
              f"pull on {w['pull_share_known']:.1%} vs {o['pull_share_known']:.1%} of known option-seconds")
        print("when:  " + "  ".join(f"{b.split()[0]} {w[f'when: {b}']:.0%}/{o[f'when: {b}']:.0%}" for _, b in BUCKETS)
              + "   (worst/other)")
        ww = W[(W["inst"] == inst) & (W["period"] == period)]
        if len(ww):
            r = ww.groupby("reason")["loss_share"].sum().sort_values(ascending=False)
            print("why losing fills got through:  " + ";  ".join(f"{k} {v:.0%}" for k, v in r.items()))
            print(f"  ...with widening on: {ww.loc[ww['widen_on'], 'loss_share'].sum():.0%};  "
                  f"in an index-jump minute: {ww.loc[ww['index_jump'], 'loss_share'].sum():.0%}")
    print(f"\nSaved failure_minutes.csv, failure_modes.csv, failure_why.csv to {REPORTS}  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
