"""SENTINEL Oct 15 - toxicity-gated layering: strategy D-L vs strategy D (development days only).

D   = the Oct 14 winner: quote at the touch, pull the stale side when >= Rs 10/lot behind the index,
      2 ticks wider when p(stressed) >= 0.5. (Fixed - nothing re-chosen here.)
D-L = ONE book with two 1-lot orders per side and ONE shared inventory / cash ledger:
        layer 1 = exactly D's order
        layer 2 = an extra order DEPTH ticks behind the touch, only while toxicity is LOW:
                  |stale lag| < Rs 10/lot AND p(stressed) < 0.5, both features known (same thresholds as D)
      Inventory limit QMAX is PER OPTION (as for T0 and D in every earlier script), shared by the two layers;
      there is no portfolio-wide limit across options. Layer 2 quotes a side only if there is room for BOTH orders on that side to fill
      (|q| + 2 <= QMAX). After FLATTEN_FROM only inventory-reducing layer-1 orders remain (layer 2 off).
DEPTH in {1, 2} ticks - two variants, fixed before running. Both are reported; neither is chosen on these days.
Checks built in: with layer 2 switched off, the D-L engine must reproduce D (run_d) fill for fill on every option,
and D's daily P&L must match strategy_d_daily.csv from Oct 14.
Same idealisation as D: pulls are instant. Scored after NSE costs (member), marked at the last mid.
Output: E:\\sentinel\\reports\\strategy_dl.csv, strategy_dl_daily.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import run_d, DEV_LAST_DAY, name_of

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2          # the D chosen on Oct 14
DEPTHS = (1, 2)
H = 60


@njit(cache=True)
def place(px_now, want, lv_px, lv_qt, is_bid, tick):
    """Returns (px, ahead, Q, replaced). Same tick = keep our place in the line."""
    if np.isnan(want):
        return np.nan, 0.0, 0.0, True
    if np.isnan(px_now) or abs(want - px_now) > tick * 0.01:
        Q = level_qty(lv_px, lv_qt, want, is_bid, tick)
        return want, (1e18 if Q < 0 else Q), Q, True
    return px_now, -1.0, -1.0, False


@njit(cache=True)
def step(px, ahead, Q, is_bid, s, bb, ba, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, tick):
    """One second of queue life for one resting order (proportional cancellations). Returns (filled, ahead, Q)."""
    at_p = 0.0; through = False
    for j in range(tr_start[s], tr_start[s + 1]):
        if abs(tr_px[j] - px) < tick * 0.01:
            at_p += tr_vol[j]
        elif (is_bid and tr_px[j] < px - 1e-9) or ((not is_bid) and tr_px[j] > px + 1e-9):
            through = True
    if is_bid:
        filled = through or (not np.isnan(ba[s]) and ba[s] <= px + 1e-9)
    else:
        filled = through or (not np.isnan(bb[s]) and bb[s] >= px - 1e-9)
    if filled:
        return True, ahead, Q
    if at_p > ahead:
        return True, ahead, Q
    ahead -= at_p
    if is_bid:
        Qo = level_qty(bpx[:, s], bqt[:, s], px, True, tick)
        top_gone = Qo == 0.0 and not np.isnan(bb[s]) and px > bb[s] + 1e-9
    else:
        Qo = level_qty(apx[:, s], aqt[:, s], px, False, tick)
        top_gone = Qo == 0.0 and not np.isnan(ba[s]) and px < ba[s] - 1e-9
    if top_gone:
        ahead = 0.0
    elif Qo >= 0 and Q >= 0:
        exp_q = Q - at_p; canc = exp_q - Qo
        if canc > 0 and exp_q > 0:
            ahead -= canc * min(ahead, exp_q) / exp_q
        if ahead < 0:
            ahead = 0.0
    return False, ahead, Qo


@njit(cache=True)
def run_dl(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
           pull_b, pull_a, widen, low, depth, use_layer2):
    n = mid.shape[0]
    f_t = np.empty(n * 4, np.int64); f_side = np.empty(n * 4, np.int64)
    f_px = np.empty(n * 4, np.float64); f_layer = np.empty(n * 4, np.int64)
    nf = 0; q = 0; cash = 0.0; max_abs_q = 0
    px = np.full(4, np.nan); ah = np.zeros(4); QQ = np.zeros(4)       # 0 bid L1, 1 ask L1, 2 bid L2, 3 ask L2
    for t in range(n - 1):
        m = mid[t]
        live = not (np.isnan(m) or np.isnan(bb[t]) or np.isnan(ba[t]) or age[t] > max_age)
        want = np.full(4, np.nan)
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
                want[0] = bid
            if qa and not pull_a[t]:
                want[1] = ask
            if use_layer2 and low[t] and t < flat_from:
                b2 = np.floor((bb[t] - depth * tick) / tick + 1e-9) * tick
                a2 = np.ceil((ba[t] + depth * tick) / tick - 1e-9) * tick
                if q + 2 <= qmax and b2 > 0:
                    want[2] = b2
                if q - 2 >= -qmax:
                    want[3] = a2
        for i in range(4):
            is_bid = i % 2 == 0
            lp = bpx[:, t] if is_bid else apx[:, t]
            lq = bqt[:, t] if is_bid else aqt[:, t]
            p_, a_, Q_, rep = place(px[i], want[i], lp, lq, is_bid, tick)
            px[i] = p_
            if rep:
                ah[i] = a_; QQ[i] = Q_
        s = t + 1
        for i in range(4):
            if np.isnan(px[i]):
                continue
            is_bid = i % 2 == 0
            filled, ah[i], QQ[i] = step(px[i], ah[i], QQ[i], is_bid, s, bb, ba, bpx, bqt, apx, aqt,
                                        tr_start, tr_px, tr_vol, tick)
            if filled:
                if is_bid:
                    q += 1; cash -= px[i]; f_side[nf] = 1
                else:
                    q -= 1; cash += px[i]; f_side[nf] = -1
                f_t[nf] = s; f_px[nf] = px[i]; f_layer[nf] = 1 + i // 2; nf += 1
                px[i] = np.nan
                if abs(q) > max_abs_q:
                    max_abs_q = abs(q)
    return f_t[:nf], f_side[:nf], f_px[:nf], f_layer[:nf], q, cash, max_abs_q


def score(a, ft, fs, fp, q, cash, lot, n):
    valid = np.flatnonzero(~np.isnan(a["mid"]))
    mark = a["mid"][valid[-1]]
    c = fill_costs(fp, fs, lot, "member")["total"] if len(ft) else np.zeros(0)
    out = {"fills": len(ft), "net_pnl": (cash + q * mark) * lot - c.sum(), "costs": c.sum(),
           "spread": 0.0, "markout": 0.0, "pf_n": 0, "mark_age_s": n - 1 - valid[-1], "end_lots": abs(q)}
    if len(ft):
        mid = a["mid"]; ref = mid[ft - 1]; fut = mid[np.minimum(ft + H, n - 1)]
        good = (ft + H < n) & np.isfinite(fut) & np.isfinite(ref)
        out["spread"] = ((ref - fp) * fs * lot - c)[good].sum()           # spread capture after costs
        out["markout"] = ((fut - ref) * fs * lot)[good].sum()            # 60 s adverse move
        out["pf_n"] = int(good.sum())
    return out


def main():
    t0 = time.time()
    daily = []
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
            keys = ["D"] + [f"D-L depth {x}" for x in DEPTHS]
            acc = {k: dict(fills=0, net_pnl=0.0, costs=0.0, spread=0.0, markout=0.0, pf_n=0, end_lots=0,
                           max_lots=0, mark_age_s=0, l2_fills=0) for k in keys}
            low_secs = unknown_secs = total_secs = 0
            for tok, a in per.items():
                if np.isnan(a["mid"]).all() or tok not in Fg:
                    continue
                g = Fg[tok].set_index("t")
                lag = g["stale_lag"].reindex(range(n)).values * lot
                ps = g["p_stressed"].reindex(range(n)).values
                lag0, ps0 = np.nan_to_num(lag, nan=0.0), np.nan_to_num(ps, nan=0.0)
                known = np.isfinite(lag) & np.isfinite(ps)
                low = known & (np.abs(lag0) < STALE_RS) & (ps0 < STRESS_P)
                low_secs += int(low.sum()); unknown_secs += int((~known).sum()); total_secs += n
                args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                        a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
                pb, pa = lag0 <= -STALE_RS, lag0 >= STALE_RS
                wd = np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64)
                # D through the new engine (layer 2 off) must equal run_d exactly
                x = run_dl(*args, pb, pa, wd, low, 1, False)
                y = run_d(*args, pb, pa, wd)
                assert (np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and np.allclose(x[2], y[2])
                        and x[4] == y[3] and np.isclose(x[5], y[4])), f"D-L engine != D on {inst} {ds} {tok}"
                runs = {"D": x}
                for depth in DEPTHS:
                    runs[f"D-L depth {depth}"] = run_dl(*args, pb, pa, wd, low, depth, True)
                for k, r in runs.items():
                    ft, fs, fp, fl, q, cash, mq = r
                    assert mq <= QMAX, f"{k}: inventory {mq} lots breached QMAX {QMAX} on {inst} {ds} {tok}"
                    sc = score(a, ft, fs, fp, q, cash, lot, n)
                    A = acc[k]
                    for f in ("fills", "net_pnl", "costs", "spread", "markout", "pf_n", "end_lots"):
                        A[f] += sc[f]
                    A["max_lots"] = max(A["max_lots"], mq); A["mark_age_s"] = max(A["mark_age_s"], sc["mark_age_s"])
                    A["l2_fills"] += int((fl == 2).sum())
            for k, A in acc.items():
                daily.append({"inst": inst, "date": ds, "strategy": k, **A,
                              "low_toxicity_option_seconds_pct": low_secs / max(total_secs, 1) * 100,
                              "unknown_feature_option_seconds_pct": unknown_secs / max(total_secs, 1) * 100})
            print(f"{inst:9s} {ds}  low-toxicity {low_secs / max(total_secs, 1) * 100:4.0f}% of option-seconds, "
                  f"features unknown {unknown_secs / max(total_secs, 1) * 100:4.0f}%  ({time.time() - t0:4.0f}s)")
    if not daily:
        raise SystemExit("no development days found")
    D = pd.DataFrame(daily)
    os.makedirs(REPORTS, exist_ok=True)
    D.to_csv(os.path.join(REPORTS, "strategy_dl_daily.csv"), index=False)
    # baseline check against Oct 14
    old = os.path.join(REPORTS, "strategy_d_daily.csv")
    if os.path.exists(old):
        o = pd.read_csv(old)
        o = o[o["setting"] == name_of(STALE_RS, (STRESS_P, STRESS_W))].set_index(["inst", "date"])["net_pnl"]
        nw = D[D["strategy"] == "D"].set_index(["inst", "date"])["net_pnl"]
        j = pd.concat([o.rename("oct14"), nw.rename("now")], axis=1)
        miss = j[j.isna().any(axis=1)]
        if len(miss):
            print(f"baseline coverage: {len(miss)} instrument-days present in only one run: "
                  + ", ".join(f"{i}/{d}" for i, d in miss.index[:5]))
        j = j.dropna()
        diff = (j["oct14"] - j["now"]).abs().max() if len(j) else np.nan
        print(f"\nbaseline check: D's daily P&L vs strategy_d_daily.csv on {len(j)} instrument-days, max difference Rs {diff:.2f}")
        assert len(j) and diff < 1.0 and len(miss) == 0, "D does not reproduce Oct 14 on every day - stop and investigate"
    rows = []
    for inst, gi in D.groupby("inst"):
        M = gi.pivot(index="date", columns="strategy", values="net_pnl")
        nd = len(M)
        print(f"\n===== {inst.upper()}: {nd} development days, after costs (Rs). Deep layer allowed in "
              f"{gi['low_toxicity_option_seconds_pct'].mean():.0f}% of option-seconds "
              f"(features unknown in {gi['unknown_feature_option_seconds_pct'].mean():.0f}%) =====")
        print(f"{'strategy':16s} {'fills/day':>9s} {'layer-2':>8s} {'net/day':>11s} {'vs D':>10s} {'better':>7s} "
              f"{'spread/fill':>11s} {'markout/fill':>12s} {'max lots':>8s}")
        for k, g in gi.groupby("strategy"):
            vs = M[k] - M["D"]
            npf = max(g["pf_n"].sum(), 1)
            r = {"inst": inst, "strategy": k, "fills_per_day": g["fills"].mean(), "layer2_fills_per_day": g["l2_fills"].mean(),
                 "net_per_day": g["net_pnl"].mean(), "vs_D_per_day": vs.mean(), "days_better_than_D": int((vs > 0).sum()),
                 "days": nd, "spread_after_costs_per_fill": g["spread"].sum() / npf,
                 "markout_60s_per_fill": g["markout"].sum() / npf, "max_inventory_lots": int(g["max_lots"].max()),
                 "end_inventory_lots_per_day": g["end_lots"].mean(), "max_secs_from_last_mid_to_close": int(g["mark_age_s"].max())}
            rows.append(r)
            print(f"{k:16s} {r['fills_per_day']:9.0f} {r['layer2_fills_per_day']:8.0f} {r['net_per_day']:+11.0f} "
                  f"{r['vs_D_per_day']:+10.0f} {r['days_better_than_D']:3d}/{nd:<3d} {r['spread_after_costs_per_fill']:+11.2f} "
                  f"{r['markout_60s_per_fill']:+12.2f} {r['max_inventory_lots']:8d}")
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "strategy_dl.csv"), index=False)
    print(f"\nmax lots = largest inventory any single option reached (shared limit QMAX = {QMAX}).")
    print("D-L helps only if 'vs D' is positive on most days. Depth 1 and 2 are both shown; picking the better one on")
    print("these same days would be in-sample. If neither beats D, plain D is what gets frozen.")
    print("Saved", os.path.join(REPORTS, "strategy_dl.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
