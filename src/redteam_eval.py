"""SENTINEL red team, step 3: attack T0 and the FROZEN strategy D on days the sniper never saw.

Snipers come from redteam_sniper.csv (dials set on calibration days only, never changed here):
  rate-matched   - realistic intensity (fill rate of the real worst windows)
  damage-matched - strongest grid attacker (target was NOT reached; labelled "max damage")
  each for the main target and the post-hoc STRESS target.
Strategies (unchanged since the Oct 16 freeze): T0 = plain quoting; D = pull stale side (|stale_lag| >= Rs 10)
+ widen 2 ticks when p_stressed >= 0.5. Missing feature -> rule cannot fire (frozen fallback).
Days evaluated (anti-circularity: none of them was used to set the dials):
  check - development days after the calibration split (up to Oct 15)
  test  - every day from Oct 16 that has data and features
Per day and attacker: net P&L after NSE costs (inventory marked at the last mid), fills, sniper fills,
+1 s markout per fill (same valid-book rules as steps 1-2). Proportional queue scenario.
Question answered: does D still cut T0's loss when someone is deliberately picking it off?
Checks: on EVERY evaluated option, attacker 'none' must equal robustness_d.run_ds fill for fill (T0 and D).
Markout cohort identical to steps 1-2 (before 15:10, full windows, valid fresh book at t-1 and t+1).
P&L convention identical to robustness_d: (cash + inventory x last mid) x lot - NSE costs per lot.
Also reported: paired daily difference D - T0 with a 90% day-bootstrap range, and feature coverage.
Output: E:\\sentinel\\reports\\redteam_eval_daily.csv, redteam_eval.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY
from robustness_d import STALE_RS, STRESS_P, STRESS_W, run_ds
from redteam_target import H, SCEN_PROP, valid_fresh
from redteam_sniper import run_snipe, FULL_END


def load_attackers():
    S = pd.read_csv(os.path.join(REPORTS, "redteam_sniper.csv"))
    S = S[S["status"] != "unavailable"]
    att = {inst: [("none", 0, 0)] for inst in INST}
    for r in S.itertuples():
        name = ("main" if r.target == "calibration" else "stress") + "/" + r.sniper
        att[r.inst].append((name, int(r.c_ticks), int(r.k_per_min)))
    return att


def eval_days():
    W = pd.read_csv(os.path.join(REPORTS, "redteam_windows.csv"))
    check = set(zip(W.loc[W["part"] == "check", "inst"], W.loc[W["part"] == "check", "date"].astype(str)))
    out = []
    for inst, sub in INST.items():
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE:
                continue
            if (inst, ds) in check:
                out.append((inst, ds, d, "check"))
            elif ds > DEV_LAST_DAY:
                out.append((inst, ds, d, "test"))
    return out


def main():
    t0 = time.time()
    att = load_attackers()
    days = eval_days()
    rows = []; nchk = 0; cov = {}
    for inst, sub in INST.items():
        lot = LOT[inst]
        tm = pd.read_parquet(os.path.join(BASE, sub, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for ins, ds, d, period in [x for x in days if x[0] == inst]:
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            if not os.path.exists(feat):
                print(f"{inst:9s} {ds}  SKIPPED (no features - run the daily pipeline for this day)")
                continue
            opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
            if opts.empty:
                continue
            grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
            n = len(grid)
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            Fg = dict(tuple(pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"]).groupby("token")))
            acc = {}
            for tok, a in per.items():
                valid = np.flatnonzero(~np.isnan(a["mid"]))
                if valid.size == 0 or tok not in Fg:          # same option universe as robustness_d
                    continue
                mark = a["mid"][valid[-1]]
                g = Fg[tok].set_index("t")
                lag_raw = g["stale_lag"].reindex(range(n)).values; ps_raw = g["p_stressed"].reindex(range(n)).values
                C = cov.setdefault(inst, [0, 0, 0]); C[0] += n; C[1] += int(np.isfinite(lag_raw).sum()); C[2] += int(np.isfinite(ps_raw).sum())
                lag0 = np.nan_to_num(lag_raw * lot, nan=0.0)
                ps0 = np.nan_to_num(ps_raw, nan=0.0)
                z = np.zeros(n, np.bool_)
                rules = {"T0": (z, z, np.zeros(n, np.int64)),
                         "D": (lag0 <= -STALE_RS, lag0 >= STALE_RS, np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64))}
                fresh = valid_fresh(a)
                base = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                        a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
                for strat, (pb, pa, wd) in rules.items():
                    x = run_ds(*base, pb, pa, wd, SCEN_PROP)                 # reference engine, no sniper
                    for aname, c, k in att[inst]:
                        ft, fs, fp, sn, q, cash, qm = run_snipe(*base, pb, pa, wd, SCEN_PROP, H, c, k)
                        assert qm <= QMAX
                        if k == 0:
                            assert np.array_equal(x[0], ft) and np.array_equal(x[1], fs) and np.allclose(x[2], fp) \
                                and x[3] == q and np.isclose(x[4], cash), f"no-sniper != run_ds: {inst} {ds} {tok} {strat}"
                            nchk += 1
                        A = acc.setdefault((strat, aname), {"net_pnl": 0.0, "fills": 0, "sniper_fills": 0,
                                                            "mk_sum": 0.0, "mk_n": 0})
                        cost = fill_costs(fp, fs, lot, "member")["total"].sum() if len(ft) else 0.0
                        A["net_pnl"] += (cash + q * mark) * lot - cost
                        A["fills"] += len(ft); A["sniper_fills"] += int(sn.sum())
                        if len(ft):
                            fi = np.minimum(ft + H, n - 1)
                            good = (ft >= 1) & (ft + H < n) & (ft < flat_from) & (ft < FULL_END) & fresh[np.maximum(ft - 1, 0)] & fresh[fi]
                            A["mk_sum"] += float(((a["mid"][fi] - a["mid"][ft - 1]) * fs * lot)[good].sum())
                            A["mk_n"] += int(good.sum())
            for (strat, aname), A in acc.items():
                rows.append({"inst": inst, "date": ds, "period": period, "strategy": strat, "attacker": aname, **A})
            print(f"{inst:9s} {ds} {period:5s} ({time.time() - t0:4.0f}s)")
    if not rows:
        raise SystemExit("no evaluation days found")
    D = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    D.to_csv(os.path.join(REPORTS, "redteam_eval_daily.csv"), index=False)
    out = []
    rng = np.random.default_rng(0)
    print("\nRED TEAM - frozen D vs T0 under attack (net Rs per day after costs; markout = +1 s, Rs per lot per fill)")
    print(f"{'inst':9s} {'period':6s} {'attacker':28s} {'days':>4s} {'T0 net/day':>11s} {'D net/day':>11s} "
          f"{'loss cut':>8s} {'D better':>8s} {'D-T0 per day [90% range]':>32s} {'T0 mk':>7s} {'D mk':>7s} "
          f"{'snipe T0':>8s} {'snipe D':>8s}")
    for (inst, period, aname), g in D.groupby(["inst", "period", "attacker"], sort=False):
        P = g.pivot(index="date", columns="strategy", values="net_pnl")
        S = g.groupby("strategy")[["mk_sum", "mk_n", "fills", "sniper_fills"]].sum()
        t0m, dm = P["T0"].mean(), P["D"].mean()
        cut = (1 - dm / t0m) * 100 if t0m < 0 else np.nan
        better = int((P["D"] > P["T0"]).sum())
        diff = (P["D"] - P["T0"]).values
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)] if len(diff) > 1 else [diff.mean()] * 2
        lo, hi = np.percentile(bs, 5), np.percentile(bs, 95)
        mk = S["mk_sum"] / S["mk_n"].clip(lower=1)
        sh = S["sniper_fills"] / S["fills"].clip(lower=1)
        out.append({"inst": inst, "period": period, "attacker": aname, "days": len(P), "t0_net_per_day": t0m,
                    "d_net_per_day": dm, "loss_cut_pct": cut, "days_d_better": better,
                    "diff_per_day": diff.mean(), "diff_lo90": lo, "diff_hi90": hi,
                    "t0_markout": mk["T0"], "d_markout": mk["D"], "t0_sniper_share": sh["T0"], "d_sniper_share": sh["D"]})
        cs = f"{cut:7.0f}%" if np.isfinite(cut) else "     n/a"
        print(f"{inst:9s} {period:6s} {aname:28s} {len(P):4d} {t0m:+11.0f} {dm:+11.0f} {cs} {better:4d}/{len(P):<3d} "
              f"{diff.mean():+10.0f} [{lo:+9.0f},{hi:+9.0f}] "
              f"{mk['T0']:+7.2f} {mk['D']:+7.2f} {sh['T0']:8.1%} {sh['D']:8.1%}")
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "redteam_eval.csv"), index=False)
    print(f"\nengine check passed on {nchk:,} option-day-strategies: no-sniper run equals run_ds fill for fill.")
    for inst, (tot, l, p_) in cov.items():
        print(f"feature coverage {inst}: stale_lag known {l / max(tot, 1):.1%}, p_stressed known {p_ / max(tot, 1):.1%} "
              f"of option-seconds (unknown = D's rule cannot fire there).")
    print("Days per period are in the 'days' column; T0 and D always use exactly the same days and options.")
    print("\nRead: D is robust to the attack if its loss cut stays clearly positive and 'D better' stays most days")
    print("under EVERY attacker, in check AND test periods. 'snipe' = share of our fills taken by the sniper:")
    print("if D's share is lower than T0's, D is dodging the informed flow, not just trading less.")
    print("Nothing here is tuned: dials from step 2, strategy frozen Oct 16. Test days so far are few - report the count.")
    print("Saved", os.path.join(REPORTS, "redteam_eval.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
