"""SENTINEL Oct 10 - queue model: realistic fills for the replay.

v1 replay assumed we are FIRST in line at our price. Here our 1-lot order joins the BACK of the line:

  on placing a quote at price P   : ahead = quantity others already show at P (MBP-5 level qty)
                                    (P better than the best price -> ahead = 0; P deeper than level 5 -> unknown,
                                    only a sweep through P fills us)
  same price next second          : keep our place (no re-queue); new price -> back of the new line
  each second, at our price P     : trades AT P eat the line from the front: ahead -= traded volume at P
                                    filled when traded volume reaches us (a partial reach counts as the full lot)
                                    trades THROUGH P (below our bid / above our ask) or the opposite best price
                                    crossing P -> the whole level is gone -> filled
  level shrinks more than traded  : the extra is cancellations. Who cancelled is invisible in MBP-5, so 3 scenarios:
                                    optimistic   - every cancellation was ahead of us
                                    proportional - cancellations are spread evenly over the line
                                    pessimistic  - cancellations come from behind us first

Also reported: 'first' = the v1 first-in-line rule, as the upper bound.
Diagnostic: how much of the queue at the best price leaves by cancellation vs by trading (this is why the
scenario choice matters).

Strategies and scoring are the same as replay.py (spread capture, adverse markouts, no costs yet).
Usage: python queue_model.py
Output: E:\\sentinel\\reports\\queue_summary.csv, C:\\quant-data\\sentinel\\replay\\queue\\fills_<inst>_<date>.parquet (proportional)
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay import (BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, EWMA_HALFLIFE_S,
                    MARKOUTS, MAX_QUOTE_AGE_S, MODE, to_ist, load_params)

OUT = os.path.join(BASE, "replay", "queue")
STRATEGIES = [("A", 1), ("T", 0), ("T", 1), ("BT", 0), ("BT", 1)]
SCENARIOS = {"first": -1, "optimistic": 0, "proportional": 1, "pessimistic": 2}
LEVELS = 5
COLS = (["instrument_token", "recv", "last_price", "volume_traded"]
        + [f"{s}_{f}_{i}" for s in ("bid", "ask") for f in ("price", "qty") for i in range(1, LEVELS + 1)])


@njit(cache=True)
def level_qty(px, qty, P, is_bid, tick):
    """Others' quantity at price P on one side. -1.0 = deeper than the visible levels (unknown)."""
    best = px[0]
    if np.isnan(best):
        return -1.0
    if (is_bid and P > best + 1e-9) or ((not is_bid) and P < best - 1e-9):
        return 0.0                                   # we would be the new best price, alone
    for i in range(px.shape[0]):
        if not np.isnan(px[i]) and abs(px[i] - P) < tick * 0.01:
            return qty[i]
    last = -1
    for i in range(px.shape[0]):
        if not np.isnan(px[i]):
            last = i
    if last >= 0 and ((is_bid and P < px[last] - 1e-9) or ((not is_bid) and P > px[last] + 1e-9)):
        return -1.0                                  # deeper than level 5
    return 0.0                                       # an empty price inside the visible book


@njit(cache=True)
def run_book_q(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, mode, k, gamma, tau_h,
               lot, qmax, tick, alpha, max_age, scen):
    n = mid.shape[0]
    f_t = np.empty(n * 2, np.int64); f_side = np.empty(n * 2, np.int64)
    f_px = np.empty(n * 2, np.float64); f_q = np.empty(n * 2, np.int64)
    nf = 0
    q = 0
    cash = 0.0
    var = 0.0
    var_init = False
    last_mid = np.nan
    b_px = np.nan; b_ahead = 0.0; b_Q = 0.0
    a_px = np.nan; a_ahead = 0.0; a_Q = 0.0
    for t in range(n - 1):
        m = mid[t]
        if not np.isnan(m):
            if not np.isnan(last_mid):
                d = m - last_mid
                if not var_init:
                    var = d * d; var_init = True
                else:
                    var = (1 - alpha) * var + alpha * d * d
            last_mid = m
        live = not (np.isnan(m) or np.isnan(bb[t]) or np.isnan(ba[t]) or age[t] > max_age)
        want_b = np.nan
        want_a = np.nan
        if live:
            if mode == 0:
                bid = np.floor((m - k * tick) / tick + 1e-9) * tick
                ask = np.ceil((m + k * tick) / tick - 1e-9) * tick
            else:
                skew = q * lot * gamma * var * tau_h if mode == 2 else 0.0
                bid = np.floor((bb[t] - k * tick - skew) / tick + 1e-9) * tick
                ask = np.ceil((ba[t] + k * tick - skew) / tick - 1e-9) * tick
                if bid > bb[t]:
                    bid = bb[t]
                if ask < ba[t]:
                    ask = ba[t]
            if bid > ba[t] - tick:
                bid = ba[t] - tick
            if ask < bb[t] + tick:
                ask = bb[t] + tick
            qb = q < qmax
            qa = q > -qmax
            if t >= flat_from:
                qb = q < 0
                qa = q > 0
            if qb and bid > 0:
                want_b = bid
            if qa:
                want_a = ask
        # --- place / keep / cancel (rounded prices: same tick = keep our place)
        if np.isnan(want_b):
            b_px = np.nan
        elif np.isnan(b_px) or abs(want_b - b_px) > tick * 0.01:
            b_px = want_b
            Q = level_qty(bpx[:, t], bqt[:, t], b_px, True, tick)
            b_ahead = 1e18 if Q < 0 else Q
            b_Q = Q
        if np.isnan(want_a):
            a_px = np.nan
        elif np.isnan(a_px) or abs(want_a - a_px) > tick * 0.01:
            a_px = want_a
            Q = level_qty(apx[:, t], aqt[:, t], a_px, False, tick)
            a_ahead = 1e18 if Q < 0 else Q
            a_Q = Q
        # --- what happens during second s
        s = t + 1
        if not np.isnan(b_px):
            at_p = 0.0
            through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - b_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] < b_px - 1e-9:
                    through = True
            filled = through or (not np.isnan(ba[s]) and ba[s] <= b_px + 1e-9)
            if not filled:
                if scen < 0:
                    filled = at_p > 0
                else:
                    filled = at_p > b_ahead
                    if not filled:
                        b_ahead -= at_p
                        Qo = level_qty(bpx[:, s], bqt[:, s], b_px, True, tick)
                        if Qo == 0.0 and not np.isnan(bb[s]) and b_px > bb[s] + 1e-9:
                            b_ahead = 0.0                     # everyone in front left; we are the best bid
                        elif Qo >= 0 and b_Q >= 0:
                            exp_q = b_Q - at_p
                            canc = exp_q - Qo
                            if canc > 0 and exp_q > 0:
                                if scen == 0:
                                    b_ahead -= canc
                                elif scen == 1:
                                    b_ahead -= canc * min(b_ahead, exp_q) / exp_q
                                else:
                                    behind = max(exp_q - b_ahead, 0.0)
                                    b_ahead -= max(canc - behind, 0.0)
                            if b_ahead < 0:
                                b_ahead = 0.0
                        b_Q = Qo
            if filled:
                q += 1; cash -= b_px
                f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px; f_q[nf] = q; nf += 1
                b_px = np.nan
        if not np.isnan(a_px):
            at_p = 0.0
            through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - a_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] > a_px + 1e-9:
                    through = True
            filled = through or (not np.isnan(bb[s]) and bb[s] >= a_px - 1e-9)
            if not filled:
                if scen < 0:
                    filled = at_p > 0
                else:
                    filled = at_p > a_ahead
                    if not filled:
                        a_ahead -= at_p
                        Qo = level_qty(apx[:, s], aqt[:, s], a_px, False, tick)
                        if Qo == 0.0 and not np.isnan(ba[s]) and a_px < ba[s] - 1e-9:
                            a_ahead = 0.0
                        elif Qo >= 0 and a_Q >= 0:
                            exp_q = a_Q - at_p
                            canc = exp_q - Qo
                            if canc > 0 and exp_q > 0:
                                if scen == 0:
                                    a_ahead -= canc
                                elif scen == 1:
                                    a_ahead -= canc * min(a_ahead, exp_q) / exp_q
                                else:
                                    behind = max(exp_q - a_ahead, 0.0)
                                    a_ahead -= max(canc - behind, 0.0)
                            if a_ahead < 0:
                                a_ahead = 0.0
                        a_Q = Qo
            if filled:
                q -= 1; cash += a_px
                f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px; f_q[nf] = q; nf += 1
                a_px = np.nan
    return f_t[:nf], f_side[:nf], f_px[:nf], f_q[:nf], q, cash


def day_arrays(day_dir, tokens, ds):
    df = pd.read_parquet(day_dir, columns=COLS)
    df = df[df["instrument_token"].isin(tokens)]
    df["recv"] = to_ist(df["recv"])
    df = df.sort_values(["instrument_token", "recv"])
    day = pd.Timestamp(ds)
    grid = pd.date_range(day + pd.Timedelta("09:20:00"), day + pd.Timedelta("15:25:00"), freq="s")
    n = len(grid)
    out, diag = {}, []
    for tok, g in df.groupby("instrument_token", sort=False):
        sec = g["recv"].dt.floor("s")
        ok = (g["bid_price_1"] > 0) & (g["ask_price_1"] > g["bid_price_1"])
        cols = {}
        for side in ("bid", "ask"):
            for i in range(1, LEVELS + 1):
                pxc, qc = f"{side}_price_{i}", f"{side}_qty_{i}"
                good = ok & (g[pxc] > 0)
                cols[f"{side}_px{i}"] = g[pxc].where(good).groupby(sec).last()
                cols[f"{side}_qt{i}"] = g[qc].where(good).groupby(sec).last()
        per = pd.DataFrame(cols).reindex(grid)
        has = per["bid_px1"].notna().values
        upd = pd.Series(np.where(has, np.arange(n), np.nan)).ffill().values
        age = np.where(np.isnan(upd), 1e9, np.arange(n) - upd)
        per = per.ffill()
        bpx = per[[f"bid_px{i}" for i in range(1, LEVELS + 1)]].values.T.copy()
        bqt = per[[f"bid_qt{i}" for i in range(1, LEVELS + 1)]].values.T.copy()
        apx = per[[f"ask_px{i}" for i in range(1, LEVELS + 1)]].values.T.copy()
        aqt = per[[f"ask_qt{i}" for i in range(1, LEVELS + 1)]].values.T.copy()
        bb, ba = bpx[0], apx[0]
        mid = (bb + ba) / 2
        # trades: volume increments, attributed to the tick's last price, bucketed by grid second
        dv = g["volume_traded"].diff()
        tr = g[(dv > 0) & (g["last_price"] > 0)]
        tsec = ((tr["recv"].dt.floor("s") - grid[0]).dt.total_seconds()).astype(np.int64).values
        keep = (tsec >= 0) & (tsec < n)
        tsec, tpx, tvol = tsec[keep], tr["last_price"].values[keep], dv.loc[tr.index].values[keep]
        order = np.argsort(tsec, kind="stable")
        tsec, tpx, tvol = tsec[order], tpx[order].astype(np.float64), tvol[order].astype(np.float64)
        tr_start = np.searchsorted(tsec, np.arange(n + 1)).astype(np.int64)
        out[tok] = dict(mid=mid, bb=bb, ba=ba, age=age.astype(np.float64), bpx=bpx, bqt=bqt, apx=apx, aqt=aqt,
                        tr_start=tr_start, tr_px=tpx, tr_vol=tvol)
        # diagnostic: how the best-bid queue shrinks when the best bid price is unchanged
        same = np.abs(bb[1:] - bb[:-1]) < TICK * 0.01
        dq = bqt[0, 1:] - bqt[0, :-1]
        traded_at_best = np.zeros(n - 1)
        for i in range(n - 1):
            s = i + 1
            v = 0.0
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tpx[j] - bb[s]) < TICK * 0.01:
                    v += tvol[j]
            traded_at_best[i] = v
        shrink = np.where(same, np.maximum(-dq, 0), 0)
        canc = np.maximum(shrink - traded_at_best, 0)
        diag.append((float(np.nansum(traded_at_best[same])), float(np.nansum(canc))))
    return grid, out, diag


def main():
    gamma, tau_h = load_params()
    alpha = 1 - 0.5 ** (1 / EWMA_HALFLIFE_S)
    print(f"gamma = {gamma:.4g}, tau_h = {tau_h:g} s, QMAX = {QMAX} lots; scenarios: {', '.join(SCENARIOS)}")
    print("our order: 1 lot, joins the BACK of the line; costs NOT included (Oct 11)\n")
    os.makedirs(OUT, exist_ok=True)
    books, diag_rows = [], []
    acc = {}                     # (inst, strategy, scenario) -> running sums, so fills never pile up in memory
    for f in glob.glob(os.path.join(OUT, "fills_*.parquet")):
        os.remove(f)
    t0 = time.time()
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE:
                continue
            opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
            if opts.empty or not glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
                continue
            grid, per, diag = day_arrays(d, set(opts["instrument_token"]), ds)
            tr_v = sum(x[0] for x in diag); cn_v = sum(x[1] for x in diag)
            diag_rows.append({"inst": inst, "date": ds, "traded_at_best": tr_v, "cancelled_at_best": cn_v})
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            keep_day = []
            for tok, a in per.items():
                valid = np.flatnonzero(~np.isnan(a["mid"]))
                if valid.size == 0:
                    continue
                mark = a["mid"][valid[-1]]
                for strat, k in STRATEGIES:
                    for scen, sc in SCENARIOS.items():
                        ft, fs, fp, fq, q, cash = run_book_q(
                            a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                            a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, MODE[strat], k, gamma, tau_h,
                            LOT[inst], QMAX, TICK, alpha, MAX_QUOTE_AGE_S, sc)
                        name = f"{strat}{k}"
                        books.append({"inst": inst, "date": ds, "token": tok, "strategy": name, "scenario": scen,
                                      "fills": len(ft), "end_inventory": q, "pnl_rs": (cash + q * mark) * LOT[inst]})
                        if len(ft):
                            mid = a["mid"]
                            ref = mid[ft - 1]
                            sc_ = (ref - fp) * fs * LOT[inst]
                            mos = {}
                            for h in MARKOUTS:
                                idx = ft + h
                                okh = idx <= len(mid) - 1
                                mo = np.full(len(ft), np.nan)
                                mo[okh] = (mid[idx[okh]] - ref[okh]) * fs[okh] * LOT[inst]
                                mos[h] = mo
                            tot = sc_ + mos[60]
                            a_ = acc.setdefault((inst, name, scen), np.zeros(9))
                            a_ += [len(ft), np.nansum(sc_), np.isfinite(sc_).sum(),
                                   np.nansum(mos[1]), np.isfinite(mos[1]).sum(),
                                   np.nansum(mos[60]), np.isfinite(mos[60]).sum(),
                                   np.nansum(tot < 0), np.isfinite(tot).sum()]
                            if scen == "proportional":
                                f = pd.DataFrame({"inst": inst, "date": ds, "token": tok, "strategy": name,
                                                  "t": ft, "side": fs, "price": fp, "spread_capture": sc_})
                                for h in MARKOUTS:
                                    f[f"mo_{h}s"] = mos[h]
                                keep_day.append(f)
            if keep_day:
                pd.concat(keep_day, ignore_index=True).to_parquet(
                    os.path.join(OUT, f"fills_{inst}_{ds}.parquet"), index=False)
            print(f"{inst:9s} {ds}  queue at best price leaves by: trades {tr_v / max(tr_v + cn_v, 1) * 100:4.0f}%  "
                  f"cancellations {cn_v / max(tr_v + cn_v, 1) * 100:4.0f}%   ({time.time() - t0:4.0f}s)")
    B = pd.DataFrame(books)
    pd.DataFrame(diag_rows).to_csv(os.path.join(REPORTS, "queue_depletion_diagnostic.csv"), index=False)
    days = B.groupby("inst")["date"].nunique()
    rows = []
    for (inst, strat, scen), g in B.groupby(["inst", "strategy", "scenario"]):
        a_ = acc.get((inst, strat, scen), np.zeros(9))
        nfill = a_[0]
        daily = g.groupby("date")["pnl_rs"].sum()
        div = lambda x, y: x / y if y > 0 else np.nan
        rows.append({"inst": inst, "strategy": strat, "scenario": scen, "days": days[inst],
                     "fills_per_day": nfill / days[inst], "pnl_per_day_rs": daily.mean(),
                     "winning_days": f"{(daily > 0).sum()}/{days[inst]}",
                     "pnl_per_fill_rs": div(g["pnl_rs"].sum(), nfill),
                     "spread_rs": div(a_[1], a_[2]), "adv_1s_rs": div(a_[3], a_[4]),
                     "adv_60s_rs": div(a_[5], a_[6]), "bad_fills_60s_pct": div(a_[7], a_[8]) * 100})
    S = pd.DataFrame(rows)
    S["scenario"] = pd.Categorical(S["scenario"], list(SCENARIOS), ordered=True)
    S = S.sort_values(["inst", "strategy", "scenario"])
    S.to_csv(os.path.join(REPORTS, "queue_summary.csv"), index=False)
    print("\nQUEUE MODEL - Rs, all options summed, before costs. 'first' = v1 first-in-line upper bound")
    print(f"{'inst':9s} {'strat':5s} {'scenario':12s} {'fills/day':>9s} {'P&L/day':>10s} {'win days':>8s} "
          f"{'P&L/fill':>8s} {'spread':>7s} {'adv+1s':>7s} {'adv+60s':>8s} {'bad%60s':>7s}")
    for _, r in S.iterrows():
        print(f"{r.inst:9s} {r.strategy:5s} {r.scenario:12s} {r.fills_per_day:9.0f} {r.pnl_per_day_rs:10.0f} "
              f"{r.winning_days:>8s} {r.pnl_per_fill_rs:8.2f} {r.spread_rs:7.2f} {r.adv_1s_rs:7.2f} "
              f"{r.adv_60s_rs:8.2f} {r.bad_fills_60s_pct:7.1f}")
    print("\nSaved", os.path.join(REPORTS, "queue_summary.csv"))


if __name__ == "__main__":
    main()
