"""SENTINEL Oct 22: ablation - what does each ingredient of the strategy really add?

Three ingredients, each switched on/off -> all 8 combinations, on the same development days:
  G  inventory skew (GLFT, PASSIVE / one-sided): skew = q x lot x gamma x sigma^2 x tau_h (replay.py "BT" rule;
                              sigma = causal EWMA of 1 s mid changes, gamma/tau_h from config). Quotes are never
                              better than the touch, so a long book only BACKS OFF its bid (stops buying) - it does
                              not lower its ask to sell faster. Symmetric GLFT (improving the reducing side) is a
                              different experiment and is not tested here.
  X  toxicity rules (frozen D): pull the stale side (|stale_lag| >= Rs 10), widen 2 ticks when p_stressed >= 0.5
  R  portfolio risk layer    : frozen Oct 20 limits, delta 30% + vega 30% of the median day's peak exposure
Baseline (all off) = T0, join the best bid/ask. Frozen D = X on; D with its risk layer = X + R.
(The plan's "C = Greeks-GLFT quoting rule" was never built; the portfolio risk layer R is the Greek-aware part.)

Per configuration and day: net P&L after NSE costs, fills, and the markout breakdown per fill (Rs per lot):
  spread = (mid before fill - fill price) x side      what we earned at the moment of the fill
  move_h = (mid h s after - mid before fill) x side   how the market moved after, h = 1, 5, 30, 60, 300 s
  cost   = NSE costs per fill
(The replay runs on a 1 s grid, so sub-second horizons such as 100 ms cannot be measured here.)
Effects: main effect of an ingredient = average over the other ingredients of (on - off), per day;
two-way interaction = whether two ingredients add up, overlap or reinforce; 90% day-block bootstrap ranges.
Checks: G-only must equal queue_model.run_book_q (BT0) and X+R (no G) must equal risk.run_port, fill for fill.
Output: E:\\sentinel\\reports\\ablation_daily.csv, ablation.csv, ablation_effects.csv
"""
import glob, itertools, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S, \
    EWMA_HALFLIFE_S, load_params
from queue_model import day_arrays, level_qty, run_book_q
from robustness_d import _cancel, STALE_RS, STRESS_P, STRESS_W, run_ds
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY
from risk import run_port, stack_day, second_greeks, _breach
from redteam_target import valid_fresh

SCEN_PROP = 1
RISK_D, RISK_V = 0.30, 0.30
HZ = (1, 5, 30, 60, 300)
CONFIGS = [(g, x, r) for g in (0, 1) for x in (0, 1) for r in (0, 1)]


def cname(g, x, r):
    s = "+".join(n for n, on in (("G", g), ("X", x), ("R", r)) if on)
    return s if s else "base (T0)"


@njit(cache=True)
def run_abl(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
            pull_b, pull_a, widen, scen, dl, vg, known, lim_d, lim_v, glft, gamma, tau_h, lot, alpha):
    """risk.run_port + optional GLFT inventory skew (per option, as queue_model mode 2)."""
    m, n = mid.shape
    cap = m * n * 2
    f_i = np.empty(cap, np.int64); f_t = np.empty(cap, np.int64); f_side = np.empty(cap, np.int64)
    f_px = np.empty(cap, np.float64)
    nf = 0
    q = np.zeros(m, np.int64); cash = np.zeros(m)
    b_px = np.full(m, np.nan); b_ahead = np.zeros(m); b_Q = np.zeros(m)
    a_px = np.full(m, np.nan); a_ahead = np.zeros(m); a_Q = np.zeros(m)
    var = np.zeros(m); var_init = np.zeros(m, np.bool_); last_mid = np.full(m, np.nan)
    for t in range(n - 1):
        Dp = 0.0; Vp = 0.0
        for i in range(m):
            Dp += q[i] * dl[i, t]; Vp += q[i] * vg[i, t]
        s = t + 1
        for i in range(m):
            mi = mid[i, t]
            if not np.isnan(mi):                       # causal EWMA variance of 1 s mid changes (as run_book_q)
                if not np.isnan(last_mid[i]):
                    d = mi - last_mid[i]
                    if not var_init[i]:
                        var[i] = d * d; var_init[i] = True
                    else:
                        var[i] = (1 - alpha) * var[i] + alpha * d * d
                last_mid[i] = mi
            live = not (np.isnan(mi) or np.isnan(bb[i, t]) or np.isnan(ba[i, t]) or age[i, t] > max_age)
            want_b = np.nan; want_a = np.nan
            if live:
                k = widen[i, t]
                capb = np.floor((bb[i, t] - k * tick) / tick + 1e-9) * tick
                capa = np.ceil((ba[i, t] + k * tick) / tick - 1e-9) * tick
                bid = capb; ask = capa
                if glft:
                    skew = q[i] * lot * gamma * var[i] * tau_h
                    bid = np.floor((bb[i, t] - k * tick - skew) / tick + 1e-9) * tick
                    ask = np.ceil((ba[i, t] + k * tick - skew) / tick - 1e-9) * tick
                    if bid > capb:
                        bid = capb
                    if ask < capa:
                        ask = capa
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
            if not np.isnan(want_b) and (_breach(Dp, dl[i, t], lim_d) or _breach(Vp, vg[i, t], lim_v)):
                want_b = np.nan
            if not np.isnan(want_a) and (_breach(Dp, -dl[i, t], lim_d) or _breach(Vp, -vg[i, t], lim_v)):
                want_a = np.nan
            if not known[i, t] and (lim_d < np.inf or lim_v < np.inf):
                if not np.isnan(want_b) and q[i] >= 0:
                    want_b = np.nan
                if not np.isnan(want_a) and q[i] <= 0:
                    want_a = np.nan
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
                    Dp += dl[i, t]; Vp += vg[i, t]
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
    return f_i[:nf], f_t[:nf], f_side[:nf], f_px[:nf], q, cash


def boot(x, rng, nb=2000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return x.mean(), np.nan, np.nan
    b = [rng.choice(x, len(x)).mean() for _ in range(nb)]
    return x.mean(), np.percentile(b, 5), np.percentile(b, 95)


def main():
    t0 = time.time()
    gamma, tau_h = load_params()
    alpha = 1 - 0.5 ** (1 / EWMA_HALFLIFE_S)
    E = pd.read_csv(os.path.join(REPORTS, "risk_exposure.csv"))
    ref = E.groupby("inst")[["max_delta_units", "max_vega_1pt"]].median()
    rows = []; nchk = 0
    for inst, sub in INST.items():
        lot = LOT[inst]
        Ld = RISK_D * ref.loc[inst, "max_delta_units"]; Lv = RISK_V * ref.loc[inst, "max_vega_1pt"]
        assert np.isfinite(Ld) and Ld > 0 and np.isfinite(Lv) and Lv > 0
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
            marks = np.array([per[t]["mid"][np.flatnonzero(np.isfinite(per[t]["mid"]))[-1]] for t in toks])
            fresh = np.vstack([valid_fresh(per[t]) for t in toks])
            core = (S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"],
                    S["tr_px"], S["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
            for g_on, x_on, r_on in CONFIGS:
                P_b, P_a, W = (pb, pa, wd) if x_on else (z, z, w0)
                ld, lv = (Ld, Lv) if r_on else (np.inf, np.inf)
                fi, ft, fs, fp, q, cash = run_abl(*core, P_b, P_a, W, SCEN_PROP, dl, vg, known, ld, lv,
                                                  bool(g_on), gamma, tau_h, float(lot), alpha)
                if (g_on, x_on, r_on) == (0, 1, 1):          # X+R must equal risk.run_port
                    x = run_port(*core, pb, pa, wd, SCEN_PROP, dl, vg, known, Ld, Lv)
                    assert np.array_equal(x[0], fi) and np.array_equal(x[1], ft) and np.array_equal(x[2], fs) \
                        and np.allclose(x[3], fp) and np.array_equal(x[4], q) and np.allclose(x[5], cash), \
                        f"run_abl != run_port {inst} {ds}"
                    nchk += 1
                if (g_on, x_on, r_on) == (0, 0, 0):          # all off must equal robustness_d.run_ds T0, per option
                    for i, tok in enumerate(toks):
                        a = per[tok]
                        y = run_ds(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                   a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S,
                                   z[i], z[i], w0[i], SCEN_PROP)
                        sel = fi == i
                        assert np.array_equal(y[0], ft[sel]) and np.array_equal(y[1], fs[sel]) and \
                            np.allclose(y[2], fp[sel]) and y[3] == q[i] and np.isclose(y[4], cash[i]), \
                            f"all-off != run_ds T0 {inst} {ds} {tok}"
                    nchk += 1
                if (g_on, x_on, r_on) == (1, 0, 0):          # G only must equal queue_model BT0, per option
                    for i, tok in enumerate(toks):
                        a = per[tok]
                        y = run_book_q(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                       a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, 2, 0, gamma, tau_h, lot,
                                       QMAX, TICK, alpha, MAX_QUOTE_AGE_S, SCEN_PROP)
                        sel = fi == i
                        assert np.array_equal(y[0], ft[sel]) and np.array_equal(y[1], fs[sel]) and \
                            np.allclose(y[2], fp[sel]), f"G-only != run_book_q BT0 {inst} {ds} {tok}"
                    nchk += 1
                c = fill_costs(fp, fs, lot, "member")["total"] if len(ft) else np.zeros(0)
                net = float(((cash + q * marks) * lot).sum() - c.sum())
                r = {"inst": inst, "date": ds, "G": g_on, "X": x_on, "R": r_on, "config": cname(g_on, x_on, r_on),
                     "net_pnl": net, "fills": len(ft), "cost_sum": float(c.sum())}
                if len(ft):
                    midm = S["mid"]
                    ref_i = midm[fi, ft - 1]; ok0 = fresh[fi, ft - 1] & (ft < flat_from)
                    r["spread_sum"] = float(((ref_i - fp) * fs * lot)[ok0].sum()); r["n_spread"] = int(ok0.sum())
                    r["cost_n"] = float(c[ok0].sum())
                    for h in HZ:
                        th = np.minimum(ft + h, n - 1)
                        okh = ok0 & (ft + h < n) & fresh[fi, th]
                        r[f"mv{h}_sum"] = float(((midm[fi, th] - ref_i) * fs * lot)[okh].sum()); r[f"n{h}"] = int(okh.sum())
                    t1 = np.minimum(ft + 1, n - 1)                # ONE cohort for net per fill at 1 s
                    ok1 = ok0 & (ft + 1 < n) & fresh[fi, t1]
                    r["net1_sum"] = float((((ref_i - fp) + (midm[fi, t1] - ref_i)) * fs * lot - c)[ok1].sum())
                    r["net1_n"] = int(ok1.sum())
                rows.append(r)
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not rows:
        raise SystemExit("no development days found")
    R = pd.DataFrame(rows).fillna(0)
    os.makedirs(REPORTS, exist_ok=True)
    R.to_csv(os.path.join(REPORTS, "ablation_daily.csv"), index=False)
    rng = np.random.default_rng(0)
    out, eff = [], []
    print("\nABLATION - all 8 combinations (development days; net Rs/day after costs; per-fill breakdown Rs/lot)")
    print("G = passive GLFT inventory skew (backs off the inventory-growing side only), X = toxicity rules (frozen D),")
    print("R = portfolio risk layer (frozen Oct 20)")
    print(f"{'inst':9s} {'config':10s} {'net/day':>12s} {'fills/day':>10s} {'spread':>7s} {'cost':>6s} "
          + " ".join(f"{str(h) + 's':>7s}" for h in HZ) + f" {'net/fill(1s)':>12s}")
    for inst, g in R.groupby("inst", sort=False):
        for gx in CONFIGS:
            h = g[(g["G"] == gx[0]) & (g["X"] == gx[1]) & (g["R"] == gx[2])]
            sp = h["spread_sum"].sum() / max(h["n_spread"].sum(), 1); co = h["cost_n"].sum() / max(h["n_spread"].sum(), 1)
            mv = {hz: h[f"mv{hz}_sum"].sum() / max(h[f"n{hz}"].sum(), 1) for hz in HZ}
            o = {"inst": inst, "config": cname(*gx), "G": gx[0], "X": gx[1], "R": gx[2], "days": len(h),
                 "net_per_day": h["net_pnl"].mean(), "fills_per_day": h["fills"].mean(), "spread": sp, "cost": co,
                 **{f"move_{hz}s": mv[hz] for hz in HZ}, **{f"n_{hz}s": int(h[f"n{hz}"].sum()) for hz in HZ},
                 "net_per_fill_1s": h["net1_sum"].sum() / max(h["net1_n"].sum(), 1)}
            out.append(o)
            print(f"{inst:9s} {o['config']:10s} {o['net_per_day']:+12.0f} {o['fills_per_day']:10.0f} {sp:+7.2f} "
                  f"{-co:+6.2f} " + " ".join(f"{mv[hz]:+7.2f}" for hz in HZ) + f" {o['net_per_fill_1s']:+12.2f}")
        # effects on net/day, per day, then day-bootstrap
        P = g.pivot_table(index="date", columns=["G", "X", "R"], values="net_pnl")
        assert P.shape[1] == 8 and np.isfinite(P.values).all(), f"{inst}: not every day has all 8 configurations"
        def col(gg, xx, rr):
            return P[(gg, xx, rr)]
        for f, idx in (("G", 0), ("X", 1), ("R", 2)):
            on = [c for c in CONFIGS if c[idx] == 1]
            diffs = sum(col(*c) - col(*(c[:idx] + (0,) + c[idx + 1:])) for c in on) / len(on)
            mean, lo, hi = boot(diffs.values, rng)
            eff.append({"inst": inst, "effect": f"main {f}", "rs_per_day": mean, "lo90": lo, "hi90": hi,
                        "days_positive": int((diffs > 0).sum()), "days": len(diffs)})
        for a, b in (("G", "X"), ("G", "R"), ("X", "R")):
            ia, ib = "GXR".index(a), "GXR".index(b)
            terms = []
            for other in (0, 1):
                def pick(va, vb):
                    c = [0, 0, 0]; c[ia] = va; c[ib] = vb; c[3 - ia - ib] = other
                    return col(*c)
                terms.append(pick(1, 1) - pick(1, 0) - pick(0, 1) + pick(0, 0))
            inter = (terms[0] + terms[1]) / 2
            mean, lo, hi = boot(inter.values, rng)
            eff.append({"inst": inst, "effect": f"{a} x {b} interaction", "rs_per_day": mean, "lo90": lo, "hi90": hi,
                        "days_positive": int((inter > 0).sum()), "days": len(inter)})
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "ablation.csv"), index=False)
    EF = pd.DataFrame(eff); EF.to_csv(os.path.join(REPORTS, "ablation_effects.csv"), index=False)
    print("\nEFFECTS on net Rs/day (main effect = average gain from switching the ingredient on; 90% day-bootstrap)")
    print("interaction > 0: the two together do better than the sum of each alone; < 0: they overlap")
    for _, e in EF.iterrows():
        print(f"{e.inst:9s} {e.effect:20s} {e.rs_per_day:+12.0f}  [{e.lo90:+11.0f}, {e.hi90:+11.0f}]  "
              f"positive {e.days_positive}/{e.days} days")
    print(f"\nengine checks passed on {nchk} day-checks: all-off == run_ds T0, X+R == risk.run_port, G-only == "
          "queue_model BT0 (fills, sides, prices, inventory, cash).")
    print("net/fill(1s) = spread - cost + 1 s move on ONE cohort (valid book before and 1 s after); other horizons")
    print("have their own counts in ablation.csv. Bootstrap ranges = day-to-day uncertainty on development days only.")
    print("Per-fill columns use fills before 15:10 with a valid fresh book (same cohort as the red team).")
    print("Saved", os.path.join(REPORTS, "ablation.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
