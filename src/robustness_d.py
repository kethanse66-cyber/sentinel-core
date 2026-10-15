"""SENTINEL Oct 15 (extra) - is strategy D's improvement real under EVERY queue assumption, and when do fills go bad?

Reviewers' strongest critique: "the back-of-queue model does most of the work - trust relative rankings, not the
rupee levels". MBP-5 cannot show where our order sits in the line, so queue_model.py brackets it with scenarios
for who cancels in front of us:
  optimistic   - every cancellation is in front of us (we move up fastest)
  proportional - cancellations spread evenly (the scenario used everywhere so far)
  pessimistic  - every cancellation is behind us (we move up slowest)
Test 1: run T0 and the FROZEN D (stale 10, stress p>=0.5 +2 ticks) under all three. D's improvement is robust only
        if it holds in all three, on most days. Nothing is re-chosen here.
Test 2: markout curve - spread captured, then the price move against us 1 / 5 / 30 / 60 s after the fill, per fill,
        for T0 and D. Shows HOW FAST adverse selection arrives (and answers "which markout horizon?").
Checks: with no rules, this engine must equal queue_model.run_book_q (T0) fill for fill in all three scenarios.
Output: E:\\sentinel\\reports\\robustness_d.csv, robustness_d_markout.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty, run_book_q
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2
SCEN = {"optimistic": 0, "proportional": 1, "pessimistic": 2}
HORIZONS = (1, 5, 30, 60)


@njit(cache=True)
def _cancel(ahead, exp_q, canc, scen):
    if canc > 0 and exp_q > 0:
        if scen == 0:
            ahead -= canc
        elif scen == 1:
            ahead -= canc * min(ahead, exp_q) / exp_q
        else:
            behind = max(exp_q - ahead, 0.0)
            ahead -= max(canc - behind, 0.0)
    return max(ahead, 0.0)


@njit(cache=True)
def run_ds(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
           pull_b, pull_a, widen, scen):
    n = mid.shape[0]
    f_t = np.empty(n * 2, np.int64); f_side = np.empty(n * 2, np.int64); f_px = np.empty(n * 2, np.float64)
    nf = 0; q = 0; cash = 0.0
    b_px = np.nan; b_ahead = 0.0; b_Q = 0.0
    a_px = np.nan; a_ahead = 0.0; a_Q = 0.0
    for t in range(n - 1):
        m = mid[t]
        live = not (np.isnan(m) or np.isnan(bb[t]) or np.isnan(ba[t]) or age[t] > max_age)
        want_b = np.nan; want_a = np.nan
        if live:
            k = widen[t]
            bid = np.floor((bb[t] - k * tick) / tick + 1e-9) * tick
            ask = np.ceil((ba[t] + k * tick) / tick - 1e-9) * tick
            if bid > ba[t] - tick:
                bid = ba[t] - tick
            if ask < bb[t] + tick:
                ask = bb[t] + tick
            qb = q < qmax; qa = q > -qmax
            if t >= flat_from:
                qb = q < 0; qa = q > 0
            if qb and bid > 0 and not pull_b[t]:
                want_b = bid
            if qa and not pull_a[t]:
                want_a = ask
        if np.isnan(want_b):
            b_px = np.nan
        elif np.isnan(b_px) or abs(want_b - b_px) > tick * 0.01:
            b_px = want_b; Q = level_qty(bpx[:, t], bqt[:, t], b_px, True, tick)
            b_ahead = 1e18 if Q < 0 else Q; b_Q = Q
        if np.isnan(want_a):
            a_px = np.nan
        elif np.isnan(a_px) or abs(want_a - a_px) > tick * 0.01:
            a_px = want_a; Q = level_qty(apx[:, t], aqt[:, t], a_px, False, tick)
            a_ahead = 1e18 if Q < 0 else Q; a_Q = Q
        s = t + 1
        if not np.isnan(b_px):
            at_p = 0.0; through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - b_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] < b_px - 1e-9:
                    through = True
            filled = through or (not np.isnan(ba[s]) and ba[s] <= b_px + 1e-9)
            if not filled:
                filled = at_p > b_ahead
                if not filled:
                    b_ahead -= at_p
                    Qo = level_qty(bpx[:, s], bqt[:, s], b_px, True, tick)
                    if Qo == 0.0 and not np.isnan(bb[s]) and b_px > bb[s] + 1e-9:
                        b_ahead = 0.0
                    elif Qo >= 0 and b_Q >= 0:
                        b_ahead = _cancel(b_ahead, b_Q - at_p, (b_Q - at_p) - Qo, scen)
                    b_Q = Qo
            if filled:
                q += 1; cash -= b_px; f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px; nf += 1; b_px = np.nan
        if not np.isnan(a_px):
            at_p = 0.0; through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - a_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] > a_px + 1e-9:
                    through = True
            filled = through or (not np.isnan(bb[s]) and bb[s] >= a_px - 1e-9)
            if not filled:
                filled = at_p > a_ahead
                if not filled:
                    a_ahead -= at_p
                    Qo = level_qty(apx[:, s], aqt[:, s], a_px, False, tick)
                    if Qo == 0.0 and not np.isnan(ba[s]) and a_px < ba[s] - 1e-9:
                        a_ahead = 0.0
                    elif Qo >= 0 and a_Q >= 0:
                        a_ahead = _cancel(a_ahead, a_Q - at_p, (a_Q - at_p) - Qo, scen)
                    a_Q = Qo
            if filled:
                q -= 1; cash += a_px; f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px; nf += 1; a_px = np.nan
    return f_t[:nf], f_side[:nf], f_px[:nf], q, cash


NCHECK = [0]
COV = {"secs": 0, "lag_known": 0, "p_known": 0}


def main():
    t0 = time.time()
    daily, mk = [], {}
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        lot = LOT[inst]
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE or not os.path.exists(feat):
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
                if valid.size == 0 or tok not in Fg:
                    continue
                mark = a["mid"][valid[-1]]
                g = Fg[tok].set_index("t")
                lag_raw = g["stale_lag"].reindex(range(n)).values * lot
                ps_raw = g["p_stressed"].reindex(range(n)).values
                COV["secs"] += n; COV["lag_known"] += int(np.isfinite(lag_raw).sum()); COV["p_known"] += int(np.isfinite(ps_raw).sum())
                # missing feature -> rule cannot fire -> quote as T0 (D's frozen fallback, same as Oct 14)
                lag0 = np.nan_to_num(lag_raw, nan=0.0)
                ps0 = np.nan_to_num(ps_raw, nan=0.0)
                args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                        a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
                z = np.zeros(n, np.bool_)
                rules = {"T0": (z, z, np.zeros(n, np.int64)),
                         "D": (lag0 <= -STALE_RS, lag0 >= STALE_RS, np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64))}
                for sname, sc in SCEN.items():
                    for strat, (pb, pa, wd) in rules.items():
                        ft, fs, fp, q, cash = run_ds(*args, pb, pa, wd, sc)
                        if strat == "T0":                                # equivalence with queue_model, EVERY option
                            x = run_book_q(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                           a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, 1, 0, 0.0, 0.0, lot, QMAX,
                                           TICK, 0.01, MAX_QUOTE_AGE_S, sc)
                            assert np.array_equal(x[0], ft) and np.array_equal(x[1], fs) and np.allclose(x[2], fp), \
                                f"engine != queue_model ({sname}) on {inst} {ds} {tok}"
                            NCHECK[0] += 1
                        key = (sname, strat)
                        A = acc.setdefault(key, {"fills": 0, "net_pnl": 0.0})
                        A["fills"] += len(ft)
                        c = fill_costs(fp, fs, lot, "member")["total"] if len(ft) else np.zeros(0)
                        A["net_pnl"] += (cash + q * mark) * lot - c.sum()
                        if len(ft):
                            mid = a["mid"]; ref = mid[ft - 1]
                            M = mk.setdefault((inst, sname, strat), {"spread": 0.0, "n_spread": 0,
                                                                     **{h: 0.0 for h in HORIZONS}, **{f"n{h}": 0 for h in HORIZONS}})
                            ok_ref = np.isfinite(ref)
                            M["spread"] += (((ref - fp) * fs * lot) - c)[ok_ref].sum(); M["n_spread"] += int(ok_ref.sum())
                            for h in HORIZONS:                           # each horizon has its own valid-fill mask
                                fut = mid[np.minimum(ft + h, n - 1)]
                                good = ok_ref & (ft + h < n) & np.isfinite(fut)
                                M[h] += ((fut - ref) * fs * lot)[good].sum(); M[f"n{h}"] += int(good.sum())
            for (sname, strat), A in acc.items():
                daily.append({"inst": inst, "date": ds, "scenario": sname, "strategy": strat, **A})
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not daily:
        raise SystemExit("no development days found")
    D = pd.DataFrame(daily)
    os.makedirs(REPORTS, exist_ok=True)
    rows = []
    print("\nTEST 1 - D vs T0 under every queue assumption (after costs, Rs per day)")
    print(f"{'inst':9s} {'queue scenario':14s} {'T0 net/day':>12s} {'D net/day':>12s} {'loss cut':>9s} {'D better':>9s}")
    for (inst, sname), g in D.groupby(["inst", "scenario"]):
        P = g.pivot(index="date", columns="strategy", values="net_pnl")
        cut = 1 - P["D"].mean() / P["T0"].mean() if P["T0"].mean() < 0 else np.nan   # N/A if T0 is profitable
        better = int((P["D"] > P["T0"]).sum())
        rows.append({"inst": inst, "scenario": sname, "t0_net_per_day": P["T0"].mean(), "d_net_per_day": P["D"].mean(),
                     "loss_cut_pct": cut * 100, "days_d_better": better, "days": len(P)})
        cut_s = f"{cut * 100:8.0f}%" if np.isfinite(cut) else "      n/a"
        print(f"{inst:9s} {sname:14s} {P['T0'].mean():+12.0f} {P['D'].mean():+12.0f} {cut_s} {better:5d}/{len(P)}")
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "robustness_d.csv"), index=False)
    print("\nTEST 2 - markout curve per fill (Rs per lot): spread earned after costs, then price move against us")
    print("(each horizon uses every fill that has that horizon available; fill counts are in robustness_d_markout.csv)")
    print(f"{'inst':9s} {'scenario':13s} {'strat':5s} {'spread':>8s} " + " ".join(f"{str(h) + ' s':>8s}" for h in HORIZONS))
    mrows = []
    for (inst, sname, strat), M in sorted(mk.items()):
        r = {"inst": inst, "scenario": sname, "strategy": strat, "spread_after_costs": M["spread"] / max(M["n_spread"], 1),
             "fills_spread": M["n_spread"], **{f"markout_{h}s": M[h] / max(M[f"n{h}"], 1) for h in HORIZONS},
             **{f"fills_{h}s": M[f"n{h}"] for h in HORIZONS}}
        mrows.append(r)
        print(f"{inst:9s} {sname:13s} {strat:5s} {r['spread_after_costs']:+8.2f} " +
              " ".join(f"{r[f'markout_{h}s']:+8.2f}" for h in HORIZONS))
    pd.DataFrame(mrows).to_csv(os.path.join(REPORTS, "robustness_d_markout.csv"), index=False)
    print(f"\nengine check passed on {NCHECK[0]:,} option-day-scenarios: T0 here equals queue_model.py fill for fill.")
    print(f"feature coverage: stale_lag known {COV['lag_known'] / max(COV['secs'], 1) * 100:.1f}%, p_stressed known "
          f"{COV['p_known'] / max(COV['secs'], 1) * 100:.1f}% of option-seconds; unknown = rule cannot fire = quote as T0.")
    print("Robust to the QUEUE assumption only: fill rules, instant pulls and mid marks are the same in all three.")
    print("D's improvement is robust if 'D better' is most days in ALL three scenarios. Markout columns show how much of")
    print("the 60 s loss has already happened after 1 s and 5 s - i.e. how fast the informed traders are.")
    print("Saved", os.path.join(REPORTS, "robustness_d.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
