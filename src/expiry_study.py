"""SENTINEL Oct 23: expiry-day study - is adverse selection worse on expiry day, and at which hour?

NIFTY options expire weekly on Tuesday; BANKNIFTY monthly (last Tuesday). On expiry day (0 days to expiry,
"0DTE") option prices react hardest to index moves (high gamma), so stale quotes should be picked off more.

For every development day, replay two strategies on all options together (proportional queue):
  T0        - join the best bid/ask (baseline)
  D+R       - frozen D toxicity rules + frozen Oct 20 portfolio risk layer (the official strategy)
Each fill is tagged with
  dte    - the option's days to expiry on that day: 0 (expiry day), 1, 2-3, 4+
  bucket - the half hour of the fill (09:20, 09:30-10:00, ..., 15:00-15:10)
and scored per lot: spread earned, NSE cost, +1 s and +60 s markout (valid fresh book before and after,
fills before 15:10 only - same cohort as the red team and the ablation).
Outputs:
  expiry_profile.csv  - per inst x strategy x dte x half hour: fills, spread, cost, markouts, net per fill
  expiry_days.csv     - per day and dte group: net P&L, fills (inventory marked at the last mid)
  expiry_profile.png  - hero figure 5: 1 s markout per fill by half hour, expiry day vs other days
The comparison 0DTE vs others uses a day-block bootstrap; the number of expiry days is small and is printed.
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from robustness_d import STALE_RS, STRESS_P, STRESS_W
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY
from risk import run_port, stack_day, second_greeks
from redteam_target import valid_fresh

SCEN_PROP = 1
RISK_D, RISK_V = 0.30, 0.30          # frozen Oct 20 risk layer (risk.py 'delta 30% + vega 30%')
MAX_MISSING_EXPIRY = 0.05            # stop if more than 5% of a day's options have no expiry date
STALE_MARK_S = 300                   # a terminal mark older than 5 minutes counts as stale
DTE_BINS = [(-1, 0, "0 (expiry)"), (0, 1, "1"), (1, 3, "2-3"), (3, 999, "4+")]


def dte_group(x):
    if not np.isfinite(x):
        return "unknown"
    for lo, hi, name in DTE_BINS:
        if lo < x <= hi:
            return name
    return "4+"


def boot_diff(a, b, rng, nb=2000):
    """Mean(a) - mean(b), resampling days within each group."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return a.mean() - b.mean(), np.nan, np.nan
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(nb)]
    return a.mean() - b.mean(), np.percentile(d, 5), np.percentile(d, 95)


def main():
    t0 = time.time()
    E = pd.read_csv(os.path.join(REPORTS, "risk_exposure.csv"))
    ref = E.groupby("inst")[["max_delta_units", "max_vega_1pt"]].median()
    fills_rows, day_rows, cov_rows = [], [], []
    for inst, sub in INST.items():
        lot = LOT[inst]
        Ld = RISK_D * ref.loc[inst, "max_delta_units"]; Lv = RISK_V * ref.loc[inst, "max_vega_1pt"]
        tm = pd.read_parquet(os.path.join(BASE, sub, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            ivp = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
            if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE or not os.path.exists(feat) or not os.path.exists(ivp):
                continue
            opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
            if opts.empty:
                continue
            exp = (pd.to_datetime(opts["expiry"], errors="coerce").dt.normalize() - pd.Timestamp(ds)).dt.days
            assert not (exp < 0).any(), f"{inst} {ds}: options with expiry before the trading date in token_map"
            miss = float(exp.isna().mean())
            assert miss <= MAX_MISSING_EXPIRY, f"{inst} {ds}: {miss:.0%} of options have no expiry date in token_map"
            dte_of = dict(zip(opts["instrument_token"], exp))
            grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
            n = len(grid)
            assert (pd.Series(grid).diff().iloc[1:] == pd.Timedelta(seconds=1)).all(), "replay grid is not 1 second per step"
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            Fg = dict(tuple(pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"]).groupby("token")))
            toks = [t for t, a in per.items() if t in Fg and np.isfinite(a["mid"]).any()]
            if not toks:
                continue
            S = stack_day(per, toks, n); m = len(toks)
            pb = np.zeros((m, n), np.bool_); pa = np.zeros((m, n), np.bool_); wd = np.zeros((m, n), np.int64)
            for i, tok in enumerate(toks):
                g = Fg[tok].set_index("t")
                lag0 = np.nan_to_num(g["stale_lag"].reindex(range(n)).values * lot, nan=0.0)
                ps0 = np.nan_to_num(g["p_stressed"].reindex(range(n)).values, nan=0.0)
                pb[i] = lag0 <= -STALE_RS; pa[i] = lag0 >= STALE_RS
                wd[i] = np.where(ps0 >= STRESS_P, STRESS_W, 0)
            z = np.zeros((m, n), np.bool_); w0 = np.zeros((m, n), np.int64)
            dl, vg, known = second_greeks(ivp, toks, grid, lot)
            last_i = np.array([np.flatnonzero(np.isfinite(per[t]["mid"]))[-1] for t in toks])
            marks = np.array([per[t]["mid"][k] for t, k in zip(toks, last_i)])
            mark_age = (n - 1 - last_i) + np.array([per[t]["age"][k] for t, k in zip(toks, last_i)])   # seconds
            stale_mark = mark_age > STALE_MARK_S
            fresh = np.vstack([valid_fresh(per[t]) for t in toks])
            dte_tok = np.array([dte_of.get(t, np.nan) for t in toks], dtype=float)
            grp_tok = np.array([dte_group(x) for x in dte_tok])
            core = (S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"],
                    S["tr_px"], S["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
            for strat, (P_b, P_a, W, ld, lv) in {"T0": (z, z, w0, np.inf, np.inf), "D+R": (pb, pa, wd, Ld, Lv)}.items():
                fi, ft, fs, fp, q, cash = run_port(*core, P_b, P_a, W, SCEN_PROP, dl, vg, known, ld, lv)[:6]
                c = fill_costs(fp, fs, lot, "member")["total"] if len(ft) else np.zeros(0)
                # per-day net by dte group (cash + marked inventory - costs of that group's options)
                opt_net = (cash + q * marks) * lot
                opt_cost = np.bincount(fi, weights=c, minlength=m) if len(ft) else np.zeros(m)
                net_ex_stale = float(((cash + np.where(stale_mark, 0, q) * marks) * lot).sum() - opt_cost.sum())
                cov_rows.append({"inst": inst, "date": ds, "strategy": strat, "missing_expiry_share": miss,
                                 "options_in_map": int(len(opts)), "options_valid_expiry": int(exp.notna().sum()),
                                 "options_unknown_expiry": int(exp.isna().sum()),
                                 "net_pnl": float(opt_net.sum() - opt_cost.sum()),
                                 "net_pnl_stale_marks_at_zero": net_ex_stale,
                                 "end_lots": int(np.abs(q).sum()), "end_lots_stale_mark": int(np.abs(q[stale_mark]).sum()),
                                 "stale_mark_value_rs": float(np.abs(q[stale_mark] * marks[stale_mark]).sum() * lot)})
                for gname in np.unique(grp_tok):
                    sel = grp_tok == gname
                    day_rows.append({"inst": inst, "date": ds, "strategy": strat, "dte": gname,
                                     "net_pnl": float(opt_net[sel].sum() - opt_cost[sel].sum()),
                                     "fills": int(np.isin(fi, np.flatnonzero(sel)).sum()), "options": int(sel.sum())})
                if not len(ft):
                    continue
                mid = S["mid"]; ref_i = mid[fi, ft - 1]
                t1 = np.minimum(ft + 1, n - 1); t60 = np.minimum(ft + 60, n - 1)
                ok = (ft >= 1) & (ft < flat_from) & (ft + 1 < n) & fresh[fi, ft - 1] & fresh[fi, t1]
                ok60 = ok & (ft + 60 < n) & fresh[fi, t60]
                bucket = np.asarray(grid[ft].floor("30min").strftime("%H:%M"))
                bucket = np.where(bucket == "09:00", "09:20", bucket)      # first bucket is 09:20-09:30
                fills_rows.append(pd.DataFrame({
                    "inst": inst, "date": ds, "strategy": strat, "dte": grp_tok[fi], "bucket": bucket,
                    "ok": ok, "ok60": ok60,
                    "spread": (ref_i - fp) * fs * lot, "cost": c,
                    "mk1": (mid[fi, t1] - ref_i) * fs * lot, "mk60": (mid[fi, t60] - ref_i) * fs * lot}))
            print(f"{inst:9s} {ds}  options by dte: "
                  + ", ".join(f"{k}={int((grp_tok == k).sum())}" for k in [b[2] for b in DTE_BINS] if (grp_tok == k).any())
                  + f"  ({time.time() - t0:4.0f}s)")
    if not fills_rows:
        raise SystemExit("no development days found")
    F = pd.concat(fills_rows, ignore_index=True)
    Dd = pd.DataFrame(day_rows)
    os.makedirs(REPORTS, exist_ok=True)
    Dd.to_csv(os.path.join(REPORTS, "expiry_days.csv"), index=False)
    Cv = pd.DataFrame(cov_rows)
    Cv.to_csv(os.path.join(REPORTS, "expiry_coverage.csv"), index=False)
    V = F[F["ok"]].copy()
    V["mk60v"] = np.where(V["ok60"], V["mk60"], np.nan)
    prof = (V.groupby(["inst", "strategy", "dte", "bucket"])
             .agg(fills=("mk1", "size"), spread=("spread", "mean"), cost=("cost", "mean"), mk1=("mk1", "mean"),
                  mk60=("mk60v", "mean"), n60=("mk60v", "count"), days=("date", "nunique")).reset_index())
    prof["net_per_fill_1s"] = prof["spread"] - prof["cost"] + prof["mk1"]
    prof.to_csv(os.path.join(REPORTS, "expiry_profile.csv"), index=False)
    rng = np.random.default_rng(0)

    print("\nEXPIRY STUDY (development days; per fill Rs/lot; fills before 15:10 with a valid fresh book)")
    print(f"{'inst':9s} {'strategy':8s} {'dte':10s} {'days':>4s} {'fills/day':>10s} {'spread':>7s} {'cost':>6s} "
          f"{'1s mk':>7s} {'60s mk':>7s} {'net/fill':>8s} {'net Rs/day':>12s}")
    tot = (V.assign(mk60v=V["mk60v"]).groupby(["inst", "strategy", "dte"])
             .agg(fills=("mk1", "size"), spread=("spread", "mean"), cost=("cost", "mean"), mk1=("mk1", "mean"),
                  mk60=("mk60v", "mean"), n60=("mk60v", "count"), days=("date", "nunique")).reset_index())
    for _, r in tot.iterrows():
        dn = Dd[(Dd["inst"] == r.inst) & (Dd["strategy"] == r.strategy) & (Dd["dte"] == r.dte)]["net_pnl"].mean()
        print(f"{r.inst:9s} {r.strategy:8s} {r.dte:10s} {r.days:4d} {r.fills / r.days:10.0f} {r.spread:+7.2f} "
              f"{-r.cost:+6.2f} {r.mk1:+7.2f} {r.mk60:+7.2f} {r.spread - r.cost + r.mk1:+8.2f} {dn:+12.0f}  "
              f"(60s n={r.n60 / max(r.fills, 1):.0%} of fills)")

    print("\nEXPIRY DAY vs OTHER DAYS - 1 s markout per fill, per-day averages, day bootstrap (90%)")
    n_unknown = int((V["dte"] == "unknown").sum())
    for (inst, strat), g in V[V["dte"] != "unknown"].groupby(["inst", "strategy"]):
        g = g.assign(is_exp=g["dte"] == "0 (expiry)")
        per_day = g.groupby(["date", "is_exp"])["mk1"].mean().reset_index()   # ONE pooled mean per date per group
        per_day["dte"] = np.where(per_day["is_exp"], "0 (expiry)", "other")
        a = per_day[per_day["is_exp"]]["mk1"]; b = per_day[~per_day["is_exp"]]["mk1"]
        if len(a) == 0:
            print(f"{inst:9s} {strat:8s} no valid expiry fills; other options {b.mean():+7.2f} on "
                  f"{per_day.loc[~per_day['is_exp'], 'date'].nunique()} dates")
            continue
        diff, lo, hi = boot_diff(a, b, rng)
        n_exp = per_day.loc[per_day["is_exp"], "date"].nunique()
        n_oth = per_day.loc[~per_day["is_exp"], "date"].nunique()
        print(f"{inst:9s} {strat:8s} expiry {a.mean():+7.2f} vs other {b.mean():+7.2f}  difference {diff:+7.2f} "
              f"[{lo:+7.2f}, {hi:+7.2f}]  (distinct expiry dates = {n_exp}, comparison dates = {n_oth})")
        # same-date check: on expiry dates only, expiry options vs the other options traded THAT day
        exp_dates = per_day.loc[per_day["is_exp"], "date"].unique()
        pv = per_day[per_day["date"].isin(exp_dates)].pivot(index="date", columns="is_exp", values="mk1")  # fill-pooled
        if {True, False} <= set(pv.columns):
            dd = (pv[True] - pv[False]).dropna()
            print(f"{'':9s} {'':8s} same-date paired (expiry minus other options, same day): {dd.mean():+7.2f} "
                  f"on {len(dd)} dates, {int((dd < 0).sum())} of them worse for expiry options")

    print("\nBY HALF HOUR - 1 s markout per fill, strategy D+R (expiry options vs all others)")
    hv = V[(V["strategy"] == "D+R") & (V["dte"] != "unknown")].assign(
        exp=lambda x: np.where(x["dte"] == "0 (expiry)", "expiry", "other"))
    H = hv.groupby(["inst", "bucket", "exp"])["mk1"].mean().unstack("exp")
    Hn = hv.groupby(["inst", "bucket", "exp"])["mk1"].size().unstack("exp").fillna(0).astype(int)
    print(H.round(2).join(Hn.add_prefix("fills_")).to_string())

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        insts = list(H.index.get_level_values(0).unique())
        fig, axes = plt.subplots(1, len(insts), figsize=(6 * len(insts), 4), squeeze=False)
        for ax, inst in zip(axes[0], insts):
            h = H.loc[inst]
            for col, style in (("other", "-o"), ("expiry", "-s")):
                if col in h:
                    ax.plot(h.index, h[col], style, label=f"{col} options")
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_title(f"{inst.upper()} - 1 s markout per fill (D+R)")
            ax.set_ylabel("Rs per lot (negative = adverse)"); ax.tick_params(axis="x", rotation=45)
            ax.legend()
        fig.tight_layout()
        out = os.path.join(REPORTS, "expiry_profile.png")
        try:
            fig.savefig(out, dpi=130)
        except PermissionError:
            out = out.replace(".png", "_new.png"); fig.savefig(out, dpi=130)
        print("\nFigure:", out)
    except ImportError:
        print("\n(matplotlib not installed - figure skipped)")
    print("Few expiry days in the sample (count printed above) - treat the expiry comparison as indicative.")
    print(f"Terminal marks: last valid mid; {int((Cv['end_lots_stale_mark'] > 0).sum())} strategy-days end holding lots marked "
          f"with a mid older than {STALE_MARK_S} s (inventory value Rs {Cv['stale_mark_value_rs'].sum():,.0f}).")
    sens = (Cv["net_pnl_stale_marks_at_zero"] - Cv["net_pnl"]).abs()
    aff = int((Cv["end_lots_stale_mark"] > 0).sum())
    print(f"Zero-mark sensitivity (stale-marked inventory valued at zero instead of its last mid): affects {aff} "
          f"strategy-days; daily net P&L changes by max Rs {sens.max():,.0f}, mean Rs {sens.mean():,.0f}. A scenario, "
          "not an error bound. Original and scenario P&L are both in expiry_coverage.csv.")
    print(f"Fills with unknown expiry excluded from every expiry comparison and the figure: {n_unknown:,}.")
    print(f"Expiry coverage: {int(Cv['options_unknown_expiry'].sum())} option-days with unknown expiry (excluded from the "
          f"expiry comparison) out of {int(Cv['options_in_map'].sum())}.")
    print(f"Options without an expiry date: max {Cv['missing_expiry_share'].max():.1%} of a day (limit {MAX_MISSING_EXPIRY:.0%}).")
    print("Comparison is descriptive (expiry options vs others, day-level means); the same-date paired line removes")
    print("date-level differences (volatility, liquidity) but not option differences. A negative markout is adverse")
    print("price movement after the fill, not proof the counterparty was informed. First/last buckets are partial.")
    print("Saved", os.path.join(REPORTS, "expiry_profile.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
