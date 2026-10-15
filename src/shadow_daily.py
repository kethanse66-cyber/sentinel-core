"""SENTINEL shadow mode (daily) - run the FROZEN strategy D on one logged day and write the daily report.

D only uses information known at each second, so replaying a finished day gives exactly the decisions it would
have made live. Days after DEV_LAST_DAY (Oct 15) are TEST days: they are only evaluated, never tuned on.
Inputs (made by the daily chain before this script): clean data, iv, toxicity features with p_stressed.
For each instrument the report shows T0 and D: fills, spread earned, price move against us at 1 / 5 / 60 s,
net P&L after member costs (marked at the last mid; and an ESTIMATE after closing leftover inventory at half the
final spread + fees, blank if the final quote is invalid), D's loss cut vs T0,
and how that compares with the development-day average (the backtest's prediction).
The evening chain (run_shadow.ps1) cleans / builds IV / features / p_stressed for EVERY day not yet built (each
script skips days already done), so any requested date is covered as long as its raw data is synced.
Usage: python shadow_daily.py 2026-10-16      (default: every logged day after DEV_LAST_DAY not yet reported)
Output: E:\\sentinel\\reports\\shadow\\shadow_results.csv (one row per instrument/day/strategy, appended),
        E:\\sentinel\\reports\\shadow\\report_<day>.txt
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import run_d, DEV_LAST_DAY, name_of

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2          # frozen D
OUTDIR = os.path.join(REPORTS, "shadow")
RESULTS = os.path.join(OUTDIR, "shadow_results.csv")          # TEST days only (after DEV_LAST_DAY)
DRYRUN = os.path.join(OUTDIR, "shadow_dryrun.csv")             # development-day dry runs, kept separate
HORIZONS = (1, 5, 60)


def run_day(inst, ds):
    root = os.path.join(BASE, INST[inst])
    tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
    tm["date"] = tm["date"].astype(str).str[:10]
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
    d = os.path.join(root, f"date={ds}")
    if opts.empty or not os.path.exists(feat) or not glob.glob(os.path.join(d, "*.parquet")):
        return None, "missing clean data / token map / features"
    F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"])
    if F["p_stressed"].notna().mean() < 0.5:
        return None, "p_stressed mostly missing - run regime_hmm.py first"
    lot = LOT[inst]
    grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
    n = len(grid)
    flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
    Fg = dict(tuple(F.groupby("token")))
    acc = {s: {"fills": 0, "marked": 0.0, "costs": 0.0, "liq": 0.0, "end_lots": 0, "spread": 0.0, "n_sp": 0,
               **{f"mo{h}": 0.0 for h in HORIZONS}, **{f"n{h}": 0 for h in HORIZONS}} for s in ("T0", "D")}
    known = secs = 0; liq_ok = True; mark_age = 0
    unk_fills = {"T0": 0, "D": 0}
    for tok, a in per.items():
        live = np.isfinite(a["mid"]) & (a["age"] <= MAX_QUOTE_AGE_S)
        valid = np.flatnonzero(~np.isnan(a["mid"]))
        if valid.size == 0:
            continue
        secs += int(live.sum())                                     # every option-second with a live book counts
        if tok not in Fg:
            lag = np.full(n, np.nan); ps = np.full(n, np.nan)       # no feature row: unknown
        else:
            g = Fg[tok].set_index("t")
            lag = g["stale_lag"].reindex(range(n)).values * lot
            ps = g["p_stressed"].reindex(range(n)).values
        sig_ok = np.isfinite(lag) & np.isfinite(ps)
        known += int((sig_ok & live).sum())
        mark = a["mid"][valid[-1]]
        mark_age = max(mark_age, (n - 1 - valid[-1]) + int(a["age"][valid[-1]]))   # seconds since that quote updated
        lb, la = a["bb"][valid[-1]], a["ba"][valid[-1]]
        # closing estimate only from a valid, FRESH final quote; one bad option blanks the instrument-day (conservative)
        if not (np.isfinite(lb) and np.isfinite(la) and lb > 0 and la > lb and mark > 0
                and a["age"][valid[-1]] <= MAX_QUOTE_AGE_S):
            liq_ok = False
        half = (la - lb) / 2 if liq_ok else 0.0
        # FROZEN D, exactly as developed and validated (strategy_d.py): each rule reads its own signal and an
        # unknown value cannot fire that rule (stale unknown -> no pull; stress unknown -> no widening).
        # Changing this policy now would change the frozen strategy, so it stays; unknown fills are counted.
        lag0, ps0 = np.nan_to_num(lag, nan=0.0), np.nan_to_num(ps, nan=0.0)
        args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
        z = np.zeros(n, np.bool_)
        rules = {"T0": (z, z, np.zeros(n, np.int64)),
                 "D": (lag0 <= -STALE_RS, lag0 >= STALE_RS, np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64))}
        for s, (pb, pa, wd) in rules.items():
            ft, fs, fp, q, cash = run_d(*args, pb, pa, wd)
            A = acc[s]
            A["fills"] += len(ft); A["marked"] += (cash + q * mark) * lot; A["end_lots"] += abs(q)
            if len(ft):
                unk_fills[s] += int((~sig_ok[ft - 1]).sum())          # ft-1 = second the quote was decided (run_d)
            if q:
                A["liq"] += abs(q) * half * lot + abs(q) * float(
                    fill_costs(np.array([mark]), np.array([-np.sign(q)]), lot, "member")["total"][0])
            if len(ft):
                c = fill_costs(fp, fs, lot, "member")["total"]
                A["costs"] += c.sum()
                mid = a["mid"]; ref = mid[ft - 1]; okr = np.isfinite(ref) & (ref > 0)
                A["spread"] += (((ref - fp) * fs * lot) - c)[okr].sum(); A["n_sp"] += int(okr.sum())
                for h in HORIZONS:
                    fut = mid[np.minimum(ft + h, n - 1)]
                    good = okr & (ft + h < n) & np.isfinite(fut)
                    A[f"mo{h}"] += ((fut - ref) * fs * lot)[good].sum(); A[f"n{h}"] += int(good.sum())
    rows = []
    for s, A in acc.items():
        rows.append({"inst": inst, "date": ds, "period": "test" if ds > DEV_LAST_DAY else "development (dry run)",
                     "strategy": s, "fills": A["fills"], "net_marked": A["marked"] - A["costs"],
                     "net_liquidated_est": (A["marked"] - A["costs"] - A["liq"]) if liq_ok else np.nan,
                     "end_lots": A["end_lots"], "fills_signal_unknown": unk_fills[s],
                     **{f"fills_scored_{h}s": A[f"n{h}"] for h in HORIZONS},
                     "spread_after_costs_per_fill": A["spread"] / max(A["n_sp"], 1),
                     **{f"markout_{h}s_per_fill": A[f"mo{h}"] / max(A[f"n{h}"], 1) for h in HORIZONS},
                     "feature_coverage_pct": known / max(secs, 1) * 100,
                     "max_terminal_mark_age_s": mark_age, "status": "ok"})
    return rows, None


def main():
    t0 = time.time()
    os.makedirs(OUTDIR, exist_ok=True)
    done = pd.read_csv(RESULTS) if os.path.exists(RESULTS) else pd.DataFrame(columns=["inst", "date", "status"])
    if len(sys.argv) > 1:
        days = sys.argv[1:]
    else:                       # every test day with features where some instrument is not yet reported OK
        feats = glob.glob(os.path.join(FEAT_DIR, "*", "date=*", "features.parquet"))
        days = sorted({f.split("date=")[-1].split(os.sep)[0] for f in feats if f.split("date=")[-1][:10] > DEV_LAST_DAY})
        fin = done["status"].isin(["ok", "excluded"])                 # excluded counts as finished
        ok = set(zip(done.loc[fin, "inst"], done.loc[fin, "date"]))
        days = [x for x in days if any((i, x) not in ok for i in INST)]
    if not days:
        print("nothing new to report (every test day with features is already reported for every instrument)")
        return
    dev = os.path.join(REPORTS, "strategy_d_daily.csv")
    pred = {}
    if os.path.exists(dev):
        dv = pd.read_csv(dev)
        for inst, g in dv.groupby("inst"):
            P = g.pivot(index="date", columns="setting", values="net_pnl")
            dname, tname = name_of(STALE_RS, (STRESS_P, STRESS_W)), name_of(None, None)
            if dname in P and tname in P:
                Pj = P[[dname, tname]].dropna()
                if len(Pj) and Pj[tname].mean() < 0:
                    pred[inst] = (1 - Pj[dname].mean() / Pj[tname].mean()) * 100
    new = []
    for ds in days:
        lines = [f"SENTINEL shadow report {ds}  ({'TEST day - frozen v1, no tuning' if ds > DEV_LAST_DAY else 'development day - dry run'})", ""]
        for inst in INST:
            if (inst, ds) in EXCLUDE:
                lines.append(f"{inst.upper()}: excluded day")
                new.append({"inst": inst, "date": ds, "strategy": "-", "status": "excluded"}); continue
            rows, err = run_day(inst, ds)
            if err:
                lines.append(f"{inst.upper()}: not run - {err}")
                new.append({"inst": inst, "date": ds, "strategy": "-", "status": f"not run: {err}"}); continue
            new += rows
            r = {x["strategy"]: x for x in rows}
            t0n, dn = r["T0"]["net_marked"], r["D"]["net_marked"]
            lines.append(f"{inst.upper()}  (danger signals known in {r['D']['feature_coverage_pct']:.0f}% of live option-seconds; "
                         f"D fills with a signal unknown: {r['D']['fills_signal_unknown']:,})")
            lines.append(f"  {'':4s} {'fills':>8s} {'spread/fill':>11s} {'1 s':>7s} {'5 s':>7s} {'60 s':>7s} {'net marked':>12s} "
                         f"{'closed (est)':>12s} {'end lots':>8s} {'scored 60 s':>11s}")
            for s in ("T0", "D"):
                x = r[s]
                lines.append(f"  {s:4s} {x['fills']:8d} {x['spread_after_costs_per_fill']:+11.2f} {x['markout_1s_per_fill']:+7.2f} "
                             f"{x['markout_5s_per_fill']:+7.2f} {x['markout_60s_per_fill']:+7.2f} {x['net_marked']:+12.0f} "
                             f"{x['net_liquidated_est']:+12.0f} {x['end_lots']:8d} {x['fills_scored_60s']:11,}")
            p = pred.get(inst, np.nan)
            ptxt = f"historical development reference {p:.0f}%, not a forecast" if np.isfinite(p) else "no development reference"
            lines.append(f"  oldest end-of-day mark used: {r['D']['max_terminal_mark_age_s']} s old")
            if t0n < 0 and dn < 0:
                lines.append(f"  D cuts the loss vs T0 by {(1 - dn / t0n) * 100:.0f}% today ({ptxt})")
            elif t0n < 0 <= dn:
                lines.append(f"  D turned T0's loss into a profit today ({ptxt}) - one day is not evidence of an edge")
            else:
                lines.append(f"  T0 was profitable today - loss cut not applicable ({ptxt})")
            lines.append("")
        lines.append("Rs per lot; spread after member costs; 1/5/60 s = SIGNED markout (mid h s later minus mid before the "
                     "fill) x side, side +1 = we bought: negative = adverse selection.")
        lines.append("Queue model (proportional), instant pulls - same assumptions as development. One day is not evidence.")
        txt = "\n".join(lines)
        print(txt + "\n")
        open(os.path.join(OUTDIR, f"report_{ds}.txt"), "w", encoding="utf-8").write(txt)
    if new:
        N = pd.DataFrame(new)
        for path, part in ((RESULTS, N[N["date"] > DEV_LAST_DAY]), (DRYRUN, N[N["date"] <= DEV_LAST_DAY])):
            if part.empty:
                continue
            old = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=part.columns)
            keys = set(zip(part["inst"], part["date"]))               # rerun = replace that instrument/day, never duplicate
            old = old[[(i, d) not in keys for i, d in zip(old["inst"], old["date"])]]
            pd.concat([old, part], ignore_index=True).to_csv(path, index=False)
            print("Saved", path)
    print(f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
