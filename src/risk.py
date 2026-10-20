"""SENTINEL Oct 20, step 2: PORTFOLIO risk limits for frozen strategy D.

Problem (risk_exposure.py): D only limits lots per option, so in a falling market every option's bid gets hit
and the book piles up one big one-sided position (NIFTY ~4,750 delta units ~ Rs 11 lakh per 1% move).

Rule tested here (the only change to D is this outer risk layer; D's quoting rules stay frozen):
  every second, before quoting, compute the portfolio's total delta and vega from current inventory and Greeks.
  A quote is NOT shown if its fill would take the portfolio beyond the limit:
     a bid fill on option i changes (Delta, Vega) by (+delta_i, +vega_i); an ask fill by (-delta_i, -vega_i)
     (a put has negative delta, so a put bid pushes Delta DOWN). The quote is blocked if the change would leave
     |Delta| > L_delta (or |Vega| > L_vega) AND make it larger than now.
  Quotes that REDUCE the exposure are always allowed, so the book can work its way back inside the limit.
All options are now simulated together (a limit couples them). With no limits the joint engine must equal
robustness_d.run_ds fill for fill on every option - checked on every day.

Limits are set as fractions of the median day's peak exposure measured in risk_exposure.csv (development days):
  none, delta 60%, delta 30%, delta 15%, delta 30% + vega 30%.
These are risk-appetite settings, not P&L-tuned parameters. Greeks: Black-76 from the 1-minute IV snapshots,
held for up to 5 minutes; unknown Greek = 0 for that option (cannot be limited) - share reported.
Output: E:\\sentinel\\reports\\risk_limits_daily.csv, risk_limits.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty
from robustness_d import run_ds, _cancel, STALE_RS, STRESS_P, STRESS_W
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY
from risk_exposure import greeks, FFILL_MAX

SCEN_PROP = 1
CONFIGS = [("none", None, None), ("delta 60%", 0.60, None), ("delta 30%", 0.30, None),
           ("delta 15%", 0.15, None), ("delta 30% + vega 30%", 0.30, 0.30)]


@njit(cache=True)
def _breach(x, dx, lim):
    y = x + dx
    return abs(y) > lim and abs(y) > abs(x)


@njit(cache=True)
def run_port(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
             pull_b, pull_a, widen, scen, dl, vg, known, lim_d, lim_v):
    """All options at once. Arrays are (m, n) / (m, L, n); tr_start (m, n+1) indexes the shared tr_px/tr_vol.
    dl, vg = delta units and Rs-per-vol-point of ONE lot of each option at each second (0 if unknown).
    known = Greeks valid. With a finite limit, an option with unknown Greeks may only quote the side that
    REDUCES its own inventory (its exposure cannot be measured, so it may not grow)."""
    m, n = mid.shape
    cap = m * n * 2
    f_i = np.empty(cap, np.int64); f_t = np.empty(cap, np.int64); f_side = np.empty(cap, np.int64)
    f_px = np.empty(cap, np.float64)
    nf = 0
    q = np.zeros(m, np.int64); cash = np.zeros(m)
    b_px = np.full(m, np.nan); b_ahead = np.zeros(m); b_Q = np.zeros(m)
    a_px = np.full(m, np.nan); a_ahead = np.zeros(m); a_Q = np.zeros(m)
    max_d = 0.0; max_v = 0.0; sum_abs_d = 0.0; blocked = 0   # avg|delta| = start-of-second samples
    for t in range(n - 1):
        Dp = 0.0; Vp = 0.0
        for i in range(m):
            Dp += q[i] * dl[i, t]; Vp += q[i] * vg[i, t]
        if abs(Dp) > max_d:
            max_d = abs(Dp)
        if abs(Vp) > max_v:
            max_v = abs(Vp)
        sum_abs_d += abs(Dp)
        s = t + 1
        for i in range(m):
            mi = mid[i, t]
            live = not (np.isnan(mi) or np.isnan(bb[i, t]) or np.isnan(ba[i, t]) or age[i, t] > max_age)
            want_b = np.nan; want_a = np.nan
            if live:
                k = widen[i, t]
                bid = np.floor((bb[i, t] - k * tick) / tick + 1e-9) * tick
                ask = np.ceil((ba[i, t] + k * tick) / tick - 1e-9) * tick
                if bid > ba[i, t] - tick:
                    bid = ba[i, t] - tick
                if ask < bb[i, t] + tick:
                    ask = bb[i, t] + tick
                qb = q[i] < qmax; qa = q[i] > -qmax
                if t >= flat_from:
                    qb = q[i] < 0; qa = q[i] > 0
                if qb and bid > 0 and not pull_b[i, t]:
                    want_b = bid
                if qa and not pull_a[i, t]:
                    want_a = ask
            # ---- portfolio risk layer ----
            # a fill on side +1 (bid) / -1 (ask) changes delta by side*dl and vega by side*vg; block the quote if
            # that change would leave |exposure| above the limit AND larger than now (reducing quotes always allowed)
            if not np.isnan(want_b) and (_breach(Dp, dl[i, t], lim_d) or _breach(Vp, vg[i, t], lim_v)):
                want_b = np.nan; blocked += 1
            if not np.isnan(want_a) and (_breach(Dp, -dl[i, t], lim_d) or _breach(Vp, -vg[i, t], lim_v)):
                want_a = np.nan; blocked += 1
            if not known[i, t] and (lim_d < np.inf or lim_v < np.inf):
                if not np.isnan(want_b) and q[i] >= 0:
                    want_b = np.nan; blocked += 1
                if not np.isnan(want_a) and q[i] <= 0:
                    want_a = np.nan; blocked += 1
            if np.isnan(want_b):
                b_px[i] = np.nan
            elif np.isnan(b_px[i]) or abs(want_b - b_px[i]) > tick * 0.01:
                b_px[i] = want_b; Q = level_qty(bpx[i, :, t], bqt[i, :, t], b_px[i], True, tick)
                b_ahead[i] = 1e18 if Q < 0 else Q; b_Q[i] = Q
            if np.isnan(want_a):
                a_px[i] = np.nan
            elif np.isnan(a_px[i]) or abs(want_a - a_px[i]) > tick * 0.01:
                a_px[i] = want_a; Q = level_qty(apx[i, :, t], aqt[i, :, t], a_px[i], False, tick)
                a_ahead[i] = 1e18 if Q < 0 else Q; a_Q[i] = Q
            # ---- fills in second s (identical to run_ds) ----
            if not np.isnan(b_px[i]):
                at_p = 0.0; through = False
                for j in range(tr_start[i, s], tr_start[i, s + 1]):
                    if abs(tr_px[j] - b_px[i]) < tick * 0.01:
                        at_p += tr_vol[j]
                    elif tr_px[j] < b_px[i] - 1e-9:
                        through = True
                filled = through or (not np.isnan(ba[i, s]) and ba[i, s] <= b_px[i] + 1e-9)
                if not filled:
                    filled = at_p > b_ahead[i]
                    if not filled:
                        b_ahead[i] -= at_p
                        Qo = level_qty(bpx[i, :, s], bqt[i, :, s], b_px[i], True, tick)
                        if Qo == 0.0 and not np.isnan(bb[i, s]) and b_px[i] > bb[i, s] + 1e-9:
                            b_ahead[i] = 0.0
                        elif Qo >= 0 and b_Q[i] >= 0:
                            b_ahead[i] = _cancel(b_ahead[i], b_Q[i] - at_p, (b_Q[i] - at_p) - Qo, scen)
                        b_Q[i] = Qo
                if filled:
                    q[i] += 1; cash[i] -= b_px[i]
                    f_i[nf] = i; f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px[i]; nf += 1; b_px[i] = np.nan
                    Dp += dl[i, t]; Vp += vg[i, t]          # later options this second see this fill
                    if abs(Dp) > max_d:
                        max_d = abs(Dp)
                    if abs(Vp) > max_v:
                        max_v = abs(Vp)
            if not np.isnan(a_px[i]):
                at_p = 0.0; through = False
                for j in range(tr_start[i, s], tr_start[i, s + 1]):
                    if abs(tr_px[j] - a_px[i]) < tick * 0.01:
                        at_p += tr_vol[j]
                    elif tr_px[j] > a_px[i] + 1e-9:
                        through = True
                filled = through or (not np.isnan(bb[i, s]) and bb[i, s] >= a_px[i] - 1e-9)
                if not filled:
                    filled = at_p > a_ahead[i]
                    if not filled:
                        a_ahead[i] -= at_p
                        Qo = level_qty(apx[i, :, s], aqt[i, :, s], a_px[i], False, tick)
                        if Qo == 0.0 and not np.isnan(ba[i, s]) and a_px[i] < ba[i, s] - 1e-9:
                            a_ahead[i] = 0.0
                        elif Qo >= 0 and a_Q[i] >= 0:
                            a_ahead[i] = _cancel(a_ahead[i], a_Q[i] - at_p, (a_Q[i] - at_p) - Qo, scen)
                        a_Q[i] = Qo
                if filled:
                    q[i] -= 1; cash[i] += a_px[i]
                    f_i[nf] = i; f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px[i]; nf += 1; a_px[i] = np.nan
                    Dp -= dl[i, t]; Vp -= vg[i, t]
                    if abs(Dp) > max_d:
                        max_d = abs(Dp)
                    if abs(Vp) > max_v:
                        max_v = abs(Vp)
    return f_i[:nf], f_t[:nf], f_side[:nf], f_px[:nf], q, cash, max_d, max_v, sum_abs_d / max(n - 1, 1), blocked


def stack_day(per, toks, n):
    m = len(toks); L = per[toks[0]]["bpx"].shape[0]
    S = {k: np.empty((m, n)) for k in ("mid", "bb", "ba", "age")}
    for k in ("bpx", "bqt", "apx", "aqt"):
        S[k] = np.empty((m, L, n))
    trs = np.empty((m, n + 1), np.int64); px, vol = [], []; off = 0
    for i, tok in enumerate(toks):
        a = per[tok]
        for k in ("mid", "bb", "ba", "age", "bpx", "bqt", "apx", "aqt"):
            S[k][i] = a[k]
        trs[i] = a["tr_start"] + off; px.append(a["tr_px"]); vol.append(a["tr_vol"]); off += len(a["tr_px"])
    S["tr_start"] = trs
    S["tr_px"] = np.concatenate(px) if px else np.zeros(0)
    S["tr_vol"] = np.concatenate(vol) if vol else np.zeros(0)
    return S


def second_greeks(ivp, toks, grid, lot):
    """Per-second delta units and Rs/vol-pt of one lot, from 1-min snapshots held up to FFILL_MAX minutes."""
    n = len(grid)
    iv = pd.read_parquet(ivp, columns=["ts", "instrument_token", "opt_type", "strike", "T", "D", "F", "iv_mid"])
    iv["ts"] = pd.to_datetime(iv["ts"])
    iv = iv[(iv["ts"] >= grid[0]) & (iv["ts"] <= grid[-1])].sort_values("ts")
    iv["iv_mid"] = iv.groupby("instrument_token")["iv_mid"].ffill(limit=FFILL_MAX)
    iv["F"] = iv.groupby("instrument_token")["F"].ffill(limit=FFILL_MAX)
    K = iv["strike"].astype(float)
    ok = (np.isfinite(iv["iv_mid"]) & (iv["iv_mid"] > 0) & np.isfinite(iv["F"]) & (iv["F"] > 0) & np.isfinite(K)
          & (K > 0) & np.isfinite(iv["T"]) & (iv["T"] > 0) & np.isfinite(iv["D"]) & (iv["D"] > 0))
    iv = iv[ok].copy()
    d_, _, v_ = greeks(iv["F"].values, iv["strike"].astype(float).values, iv["T"].values, iv["iv_mid"].values,
                       iv["D"].values, (iv["opt_type"] == "CE").values)
    iv["dl"] = d_ * lot; iv["vg"] = v_ * lot / 100.0
    iv["sec"] = ((iv["ts"] - grid[0]).dt.total_seconds()).astype(int)
    m = len(toks)
    dl = np.full((m, n), np.nan); vg = np.full((m, n), np.nan)
    G = dict(tuple(iv.groupby("instrument_token")))
    for i, tok in enumerate(toks):
        if tok in G:
            g = G[tok].drop_duplicates("sec", keep="last").set_index("sec")
            dl[i] = g["dl"].reindex(range(n)).ffill(limit=60 * FFILL_MAX).values
            vg[i] = g["vg"].reindex(range(n)).ffill(limit=60 * FFILL_MAX).values
    known = np.isfinite(dl) & np.isfinite(vg)
    return np.nan_to_num(dl), np.nan_to_num(vg), known


def main():
    t0 = time.time()
    E = pd.read_csv(os.path.join(REPORTS, "risk_exposure.csv"))
    ref = E.groupby("inst")[["max_delta_units", "max_vega_1pt"]].median()       # median day's peak exposure
    for inst in INST:
        assert inst in ref.index and np.isfinite(ref.loc[inst]).all() and (ref.loc[inst] > 0).all(), \
            f"risk_exposure.csv has no valid reference exposure for {inst} - run risk_exposure.py first"
    rows = []; nchk = 0; known_all = []
    for inst, sub in INST.items():
        lot = LOT[inst]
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
            grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
            n = len(grid)
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            Fg = dict(tuple(pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"]).groupby("token")))
            toks = [t for t, a in per.items() if t in Fg and np.isfinite(a["mid"]).any()]   # same universe as D results
            if not toks:
                continue
            S = stack_day(per, toks, n)
            m = len(toks)
            pb = np.zeros((m, n), np.bool_); pa = np.zeros((m, n), np.bool_); wd = np.zeros((m, n), np.int64)
            for i, tok in enumerate(toks):
                g = Fg[tok].set_index("t")
                lag0 = np.nan_to_num(g["stale_lag"].reindex(range(n)).values * lot, nan=0.0)
                ps0 = np.nan_to_num(g["p_stressed"].reindex(range(n)).values, nan=0.0)
                pb[i] = lag0 <= -STALE_RS; pa[i] = lag0 >= STALE_RS
                wd[i] = np.where(ps0 >= STRESS_P, STRESS_W, 0)
            dl, vg, known = second_greeks(ivp, toks, grid, lot)
            known_all.append(known.mean())
            marks = np.array([per[t]["mid"][np.flatnonzero(np.isfinite(per[t]["mid"]))[-1]] for t in toks])
            base = (S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"],
                    S["tr_px"], S["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S, pb, pa, wd, SCEN_PROP, dl, vg, known)
            for name, fd, fv in CONFIGS:
                Ld = np.inf if fd is None else fd * ref.loc[inst, "max_delta_units"]
                Lv = np.inf if fv is None else fv * ref.loc[inst, "max_vega_1pt"]
                fi, ft, fs, fp, q, cash, mxd, mxv, avgd, blk = run_port(*base, Ld, Lv)
                if name == "none":                       # joint engine with no limit == per-option run_ds
                    for i, tok in enumerate(toks):
                        a = per[tok]
                        x = run_ds(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                   a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S,
                                   pb[i], pa[i], wd[i], SCEN_PROP)
                        sel = fi == i
                        assert np.array_equal(x[0], ft[sel]) and np.array_equal(x[1], fs[sel]) and \
                            np.allclose(x[2], fp[sel]) and x[3] == q[i] and np.isclose(x[4], cash[i]), \
                            f"joint engine != run_ds {inst} {ds} {tok}"
                        nchk += 1
                cost = fill_costs(fp, fs, lot, "member")["total"].sum() if len(ft) else 0.0
                net = float(((cash + q * marks) * lot).sum() - cost)
                rows.append({"inst": inst, "date": ds, "config": name, "lim_delta": Ld, "lim_vega": Lv,
                             "net_pnl": net, "fills": len(ft), "max_abs_delta": mxd, "avg_abs_delta": avgd,
                             "max_abs_vega": mxv, "blocked_quotes": blk})
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not rows:
        raise SystemExit("no development days found")
    R = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    R.to_csv(os.path.join(REPORTS, "risk_limits_daily.csv"), index=False)
    out = []
    print("\nPORTFOLIO LIMITS ON FROZEN D (development days; net Rs/day after costs; delta in index units)")
    print(f"{'inst':9s} {'config':22s} {'limit':>7s} {'net/day':>12s} {'vs none':>11s} {'better':>7s} {'fills/day':>10s} "
          f"{'max|delta|':>10s} {'avg|delta|':>10s} {'max|vega| Rs':>12s}")
    for inst, g in R.groupby("inst", sort=False):
        P = g.pivot(index="date", columns="config", values="net_pnl")
        for name, _, _ in CONFIGS:
            h = g[g["config"] == name]
            diff = (P[name] - P["none"]).mean()
            better = int((P[name] > P["none"]).sum())
            lim = h["lim_delta"].iloc[0]
            out.append({"inst": inst, "config": name, "lim_delta": lim, "lim_vega": h["lim_vega"].iloc[0],
                        "net_per_day": h["net_pnl"].mean(), "diff_vs_none": diff, "days_better": better, "days": len(P),
                        "fills_per_day": h["fills"].mean(), "max_abs_delta": h["max_abs_delta"].max(),
                        "avg_abs_delta": h["avg_abs_delta"].mean(), "max_abs_vega": h["max_abs_vega"].max()})
            ls = "   none" if not np.isfinite(lim) else f"{lim:7.0f}"
            print(f"{inst:9s} {name:22s} {ls} {h['net_pnl'].mean():+12.0f} {diff:+11.0f} {better:3d}/{len(P):<3d} "
                  f"{h['fills'].mean():10.0f} {h['max_abs_delta'].max():10.0f} {h['avg_abs_delta'].mean():10.0f} "
                  f"{h['max_abs_vega'].max():12.0f}")
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "risk_limits.csv"), index=False)
    print(f"\nengine check passed on {nchk:,} option-days: joint engine with no limit equals run_ds fill for fill.")
    print(f"Greeks (delta AND vega) known for {np.mean(known_all):.1%} of option-seconds; under a limit, an option with")
    print("unknown Greeks may only quote the side that reduces its own inventory.")
    print("Exposure is updated and the peak recorded after EVERY fill. max|delta| can still exceed the limit through")
    print("Greek drift (Greeks change each minute while inventory is held) - that is the remaining overshoot.")
    print("A bid and an ask fill on the same option move delta by exactly opposite amounts, so they cannot breach.")
    print("Read: a good limit cuts max|delta| a lot while costing little (or even helping) net P&L. Limits are")
    print("risk-appetite choices from development days; they are re-checked, never re-tuned, on test days.")
    print("Saved", os.path.join(REPORTS, "risk_limits.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
