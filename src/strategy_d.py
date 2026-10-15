"""SENTINEL Oct 14 - strategy D: the danger signals from Oct 13 control our quotes (development days only).

Base: T0 = quote at the best bid / ask, 1 lot, queue model (we join the BACK of the line, proportional cancellations),
exactly as queue_model.py. Strategy D adds two rules, both decided from information known when the quote is set
(end of second t, features file):
  1. STALE rule  - if our quote is >= theta_s Rs per lot behind the index on one side, pull THAT side only:
                   stale_lag > 0 (option should be higher)  -> our ASK is the stale, threatened one -> no ask
                   stale_lag < 0 (option should be lower)   -> our BID is threatened             -> no bid
  2. STRESS rule - if the HMM says p(stressed) >= theta_p, quote w ticks further away (both sides).
Calibration grid (fixed before running, development days only):
  theta_s in {off, 10, 20, 40} Rs/lot  x  stress in {off, (0.5, 1 tick), (0.5, 2), (0.9, 1), (0.9, 2)}  = 20 settings
Scored per setting, after NSE costs (member):
  net P&L per day = (cash + end inventory x last mid) x lot - costs, summed over all options   <- includes inventory
  per fill        = spread capture + 60 s markout - costs                                         (same as Oct 13)
The best setting by net P&L per day is "D". The full day-by-setting P&L table is saved for the Oct 15
selection-risk check (PBO / deflated Sharpe): choosing the best of 20 on the same days flatters it.
Output: E:\\sentinel\\reports\\strategy_d.csv, strategy_d_daily.csv
"""
import glob, os, time, itertools
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty, run_book_q
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR

DEV_LAST_DAY = "2026-10-15"                # schedule: development = up to Oct 15, test = Oct 16 onward (frozen)
SCEN = 1                                   # proportional cancellations
STALE = [None, 10, 20, 40]
STRESS = [None, (0.5, 1), (0.5, 2), (0.9, 1), (0.9, 2)]
H = 60


@njit(cache=True)
def run_d(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
          pull_b, pull_a, widen):
    """queue_model.run_book_q, mode T (quote at touch), proportional scenario, plus per-second pull / widen."""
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
            b_px = want_b
            Q = level_qty(bpx[:, t], bqt[:, t], b_px, True, tick)
            b_ahead = 1e18 if Q < 0 else Q; b_Q = Q
        if np.isnan(want_a):
            a_px = np.nan
        elif np.isnan(a_px) or abs(want_a - a_px) > tick * 0.01:
            a_px = want_a
            Q = level_qty(apx[:, t], aqt[:, t], a_px, False, tick)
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
                        exp_q = b_Q - at_p; canc = exp_q - Qo
                        if canc > 0 and exp_q > 0:
                            b_ahead -= canc * min(b_ahead, exp_q) / exp_q
                        if b_ahead < 0:
                            b_ahead = 0.0
                    b_Q = Qo
            if filled:
                q += 1; cash -= b_px
                f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px; nf += 1
                b_px = np.nan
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
                        exp_q = a_Q - at_p; canc = exp_q - Qo
                        if canc > 0 and exp_q > 0:
                            a_ahead -= canc * min(a_ahead, exp_q) / exp_q
                        if a_ahead < 0:
                            a_ahead = 0.0
                    a_Q = Qo
            if filled:
                q -= 1; cash += a_px
                f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px; nf += 1
                a_px = np.nan
    return f_t[:nf], f_side[:nf], f_px[:nf], q, cash


def name_of(ts, st):
    a = "stale off" if ts is None else f"stale {ts}"
    b = "stress off" if st is None else f"stress p>={st[0]} +{st[1]}t"
    return f"{a} | {b}"


COVER = []


def main():
    t0 = time.time()
    settings = list(itertools.product(STALE, STRESS))
    daily = []                                     # one row per (inst, date, setting)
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
            F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"])
            p_ok = F["p_stressed"].dropna()
            assert ((p_ok >= 0) & (p_ok <= 1)).all(), f"p_stressed outside [0,1] on {inst} {ds}"
            COVER.append({"inst": inst, "date": ds, "stale_known_pct": F["stale_lag"].notna().mean() * 100,
                          "p_stressed_known_pct": F["p_stressed"].notna().mean() * 100})
            Fg = dict(tuple(F.groupby("token")))
            acc = {s: [0, 0.0, 0.0, 0.0, 0, 0.0, 0] for s in settings}  # fills, pnl, costs, per-fill sum, n, liq, |inv|
            checked = False
            for tok, a in per.items():
                valid = np.flatnonzero(~np.isnan(a["mid"]))
                if valid.size == 0 or tok not in Fg:
                    continue
                mark = a["mid"][valid[-1]]
                half_spread = (a["ba"][valid[-1]] - a["bb"][valid[-1]]) / 2
                if not checked:                                   # regression: no-rule D must equal queue_model T0
                    z = np.zeros(n, np.bool_)
                    x = run_book_q(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                   a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, 1, 0, 0.0, 0.0, lot, QMAX, TICK,
                                   0.01, MAX_QUOTE_AGE_S, SCEN)
                    y = run_d(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                              a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S, z, z,
                              np.zeros(n, np.int64))
                    assert (np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and np.allclose(x[2], y[2])
                            and x[4] == y[3] and np.isclose(x[5], y[4])), f"D(no rules) != queue_model T0 on {inst} {ds} {tok}"
                    checked = True
                g = Fg[tok].set_index("t")
                lag = g["stale_lag"].reindex(range(n)).values * lot          # Rs per lot, NaN = unknown -> no pull
                ps = g["p_stressed"].reindex(range(n)).values
                for (ts, st) in settings:
                    pull_a = np.zeros(n, np.bool_); pull_b = np.zeros(n, np.bool_)
                    if ts is not None:
                        pull_a = np.nan_to_num(lag, nan=0.0) >= ts
                        pull_b = np.nan_to_num(lag, nan=0.0) <= -ts
                    widen = np.zeros(n, np.int64)
                    if st is not None:
                        widen = np.where(np.nan_to_num(ps, nan=0.0) >= st[0], st[1], 0).astype(np.int64)
                    ft, fs, fp, q, cash = run_d(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"],
                                                a["aqt"], a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK,
                                                MAX_QUOTE_AGE_S, pull_b, pull_a, widen)
                    r = acc[(ts, st)]
                    r[0] += len(ft)
                    r[1] += (cash + q * mark) * lot
                    if q != 0:                                    # cost of actually closing leftover inventory
                        r[5] += abs(q) * half_spread * lot + abs(q) * float(fill_costs(np.array([mark]), np.array([-np.sign(q)]), lot, "member")["total"][0])
                        r[6] += abs(q)
                    if len(ft):
                        c = fill_costs(fp, fs, lot, "member")["total"]
                        r[2] += c.sum()
                        mid = a["mid"]; ref = mid[ft - 1]
                        ok = ft + H < n
                        fut = mid[np.minimum(ft + H, n - 1)]
                        good = ok & np.isfinite(fut) & np.isfinite(ref)
                        r[3] += (((ref - fp) * fs + (fut - ref) * fs) * lot - c)[good].sum()
                        r[4] += int(good.sum())
            for s, r in acc.items():
                daily.append({"inst": inst, "date": ds, "setting": name_of(*s), "fills": r[0],
                              "net_pnl": r[1] - r[2], "net_pnl_liquidated": r[1] - r[2] - r[5], "costs": r[2],
                              "pf_sum": r[3], "pf_n": r[4], "end_inventory_lots": r[6]})
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not daily:
        raise SystemExit("no development days with fills and features found")
    D = pd.DataFrame(daily)
    C = pd.DataFrame(COVER)
    print("\nfeature coverage (option-seconds; unknown = rule cannot fire = quote as T0):")
    for inst, g in C.groupby("inst"):
        print(f"  {inst}: stale_lag known {g['stale_known_pct'].mean():.1f}%, p_stressed known {g['p_stressed_known_pct'].mean():.1f}% "
              f"(worst day {g['stale_known_pct'].min():.1f}% / {g['p_stressed_known_pct'].min():.1f}%)")
    print("  regression check passed: D with no rules reproduces queue_model T0 exactly (first option of every day)")
    os.makedirs(REPORTS, exist_ok=True)
    D.to_csv(os.path.join(REPORTS, "strategy_d_daily.csv"), index=False)
    rows = []
    base_name = name_of(None, None)
    for inst, gi in D.groupby("inst"):
        nd = gi["date"].nunique()
        base_day = gi[gi["setting"] == base_name]["net_pnl"].mean()
        print(f"\n===== {inst.upper()}: {nd} development days, T0 + rules, queue model, after costs (Rs) =====")
        print(f"{'setting':34s} {'fills/day':>9s} {'marked/day':>10s} {'vs T0':>9s} {'liquidated':>10s} {'end lots':>8s} "
              f"{'net/fill(60s)':>13s} {'+days':>6s}")
        for s, g in sorted(gi.groupby("setting"), key=lambda x: -x[1]["net_pnl"].mean()):
            r = {"inst": inst, "setting": s, "fills_per_day": g["fills"].mean(), "net_per_day": g["net_pnl"].mean(),
                 "vs_T0_per_day": g["net_pnl"].mean() - base_day,
                 "net_liquidated_per_day": g["net_pnl_liquidated"].mean(),
                 "end_inventory_lots_per_day": g["end_inventory_lots"].mean(),
                 "net_per_fill_60s": g["pf_sum"].sum() / max(g["pf_n"].sum(), 1),
                 "plus_days": int((g["net_pnl"] > 0).sum()), "days": nd}
            rows.append(r)
            tag = "  <- T0 (no rules)" if s == base_name else ""
            print(f"{s:34s} {r['fills_per_day']:9.0f} {r['net_per_day']:+10.0f} {r['vs_T0_per_day']:+9.0f} "
                  f"{r['net_liquidated_per_day']:+10.0f} {r['end_inventory_lots_per_day']:8.0f} "
                  f"{r['net_per_fill_60s']:+13.2f} {r['plus_days']:3d}/{nd}{tag}")
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(REPORTS, "strategy_d.csv"), index=False)
    for inst, g in S.groupby("inst"):
        best = g.sort_values("net_per_day", ascending=False).iloc[0]
        print(f"\n{inst.upper()} strategy D (best on development days): {best['setting']}  "
              f"net {best['net_per_day']:+.0f}/day vs T0 {best['net_per_day'] - best['vs_T0_per_day']:+.0f}/day")
    print("\nmarked = cash + leftover inventory at the last mid, after costs; liquidated = also pays half spread + costs to close it.")
    print("IDEALISED: a pulled or widened quote is gone instantly (no cancel latency) - an upper bound on what the rules can do.")
    print("Best-of-20 on the same days is optimistic: Oct 15 measures how optimistic (PBO / deflated Sharpe).")
    print("Saved", os.path.join(REPORTS, "strategy_d.csv"), "and strategy_d_daily.csv", f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
