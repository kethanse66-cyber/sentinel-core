"""SENTINEL Oct 9 - replay engine v1.

Plays back each logged day second by second (09:20-15:25). Every second, for every option, a strategy
posts one bid and one ask (1 lot each); the recording then decides whether they were hit.

Timing (no look-ahead):
  end of second t   : strategy sees mid, best bid/ask, its own inventory -> posts quotes
  during second t+1 : FILL if a trade prints at or below our bid (buy) / at or above our ask (sell),
                      or the market's best ask drops to our bid / best bid rises to our ask.
                      v1 = OPTIMISTIC: we are first in the queue at our price (queue model is Oct 10).
Fills are at OUR quote price (we are passive). One lot per side per second at most.

Strategies:
  A<k>   mid-based, fixed : bid/ask = mid -/+ k ticks (can sit INSIDE the market spread - kept as the
                            v1.0 reference: a slow quoter inside the spread is picked off)
  T<k>   touch, fixed     : bid = best bid - k ticks, ask = best ask + k ticks (k = 0 joins the best price;
                            never improves on the market)
  BT<k>  touch + GLFT     : as T<k>, both quotes shifted by the inventory skew
                            skew = q * lot * gamma * sigma^2 * tau_h (sigma = causal EWMA of 1-second mid
                            changes in Rs; gamma, tau_h from config/greeks_glft.json); never better than the touch
Both: never cross the market, max |inventory| = QMAX lots, after 15:10 only quote the side that reduces
inventory, open lots marked to the last mid at 15:25.

Scored per fill (Rs per lot, + = good for us), with ref_mid = the mid our quote was centred on:
  spread capture   = (ref_mid - price) * side       what we earned at the moment of the fill
  adverse markout  = (mid[t+h] - ref_mid) * side    how the market moved after the fill (toxicity), h = 1/5/30/60 s
  total            = spread capture + adverse markout
Fills without a full h-second future are excluded from that horizon. No quotes while the book is older
than MAX_QUOTE_AGE_S (stale data).
Costs (STT, exchange fees...) are NOT included yet - they are Oct 11.

Usage: python replay.py
Output: C:\\quant-data\\sentinel\\replay\\v1\\fills.parquet, E:\\sentinel\\reports\\replay_v1_summary.csv
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
from numba import njit

BASE = r"C:\quant-data\sentinel"
REPORTS = r"E:\sentinel\reports"
CONFIG = r"E:\sentinel\config\greeks_glft.json"
OUT = os.path.join(BASE, "replay", "v1")
INST = {"nifty": "clean", "banknifty": "clean_banknifty"}
LOT = {"nifty": 65, "banknifty": 30}          # NSE lot sizes (units per lot) - verify against current circular
EXCLUDE = {("banknifty", "2026-09-22"), ("nifty", "2026-10-08"), ("banknifty", "2026-10-08")}       # partial day
TICK = 0.05
QMAX = 5                                      # max open lots per option, either side
MAX_QUOTE_AGE_S = 10                          # do not quote off a book older than this
FLATTEN_FROM = "15:10:00"                     # after this only reduce inventory
EWMA_HALFLIFE_S = 300
MARKOUTS = (1, 5, 30, 60)
STRATEGIES = [("A", 1), ("T", 0), ("T", 1), ("T", 2), ("BT", 0), ("BT", 1), ("BT", 2)]
MODE = {"A": 0, "T": 1, "BT": 2}
COLS = ["instrument_token", "recv", "last_price", "volume_traded", "bid_price_1", "ask_price_1"]


def to_ist(s):
    if pd.api.types.is_numeric_dtype(s):
        mx = s.max()
        unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        s = pd.to_datetime(s, unit=unit, utc=True)
    else:
        s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def load_params():
    gamma, tau_h = 3.179e-3, 1.3
    try:
        cfg = json.load(open(CONFIG))
        flat = {}
        def walk(d, pre=""):
            for k, v in d.items():
                if isinstance(v, dict):
                    walk(v, pre + k + ".")
                else:
                    flat[(pre + k).lower()] = v
        walk(cfg)
        for k, v in flat.items():
            if "gamma" in k and "lambda" not in k and isinstance(v, (int, float)) and 0 < v < 10:
                gamma = float(v)
            if ("tau_h" in k or k.endswith("tau")) and isinstance(v, (int, float)) and 0 < v < 1e4:
                tau_h = float(v)
    except Exception:
        pass
    return gamma, tau_h


@njit(cache=True)
def run_book(mid, bb, ba, age, tmin, tmax, flat_from, mode, k, gamma, tau_h, lot, qmax, tick, alpha, max_age):
    """One option, one day. Returns fill arrays and final inventory/cash (per unit, Rs)."""
    n = mid.shape[0]
    f_t = np.empty(n * 2, np.int64)
    f_side = np.empty(n * 2, np.int64)
    f_px = np.empty(n * 2, np.float64)
    f_q = np.empty(n * 2, np.int64)
    nf = 0
    q = 0
    cash = 0.0
    var = 0.0
    var_init = False
    last_mid = np.nan
    for t in range(n - 1):
        m = mid[t]
        if not np.isnan(m):
            if not np.isnan(last_mid):
                d = m - last_mid
                if not var_init:
                    var = d * d
                    var_init = True
                else:
                    var = (1 - alpha) * var + alpha * d * d
            last_mid = m
        if np.isnan(m) or np.isnan(bb[t]) or np.isnan(ba[t]) or age[t] > max_age:
            continue
        if mode == 0:
            bid = np.floor((m - k * tick) / tick + 1e-9) * tick
            ask = np.ceil((m + k * tick) / tick - 1e-9) * tick
        else:
            skew = 0.0
            if mode == 2:
                skew = q * lot * gamma * var * tau_h
            bid = np.floor((bb[t] - k * tick - skew) / tick + 1e-9) * tick
            ask = np.ceil((ba[t] + k * tick - skew) / tick - 1e-9) * tick
            if bid > bb[t]:
                bid = bb[t]
            if ask < ba[t]:
                ask = ba[t]
        # never cross the market
        if bid > ba[t] - tick:
            bid = ba[t] - tick
        if ask < bb[t] + tick:
            ask = bb[t] + tick
        quote_bid = q < qmax
        quote_ask = q > -qmax
        if t >= flat_from:
            quote_bid = q < 0
            quote_ask = q > 0
        s = t + 1
        if quote_bid and bid > 0:
            hit = False
            if not np.isnan(tmin[s]) and tmin[s] <= bid + 1e-9:
                hit = True
            if not np.isnan(ba[s]) and ba[s] <= bid + 1e-9:
                hit = True
            if hit:
                q += 1
                cash -= bid
                f_t[nf] = s; f_side[nf] = 1; f_px[nf] = bid; f_q[nf] = q; nf += 1
        if quote_ask:
            hit = False
            if not np.isnan(tmax[s]) and tmax[s] >= ask - 1e-9:
                hit = True
            if not np.isnan(bb[s]) and bb[s] >= ask - 1e-9:
                hit = True
            if hit:
                q -= 1
                cash += ask
                f_t[nf] = s; f_side[nf] = -1; f_px[nf] = ask; f_q[nf] = q; nf += 1
    return f_t[:nf], f_side[:nf], f_px[:nf], f_q[:nf], q, cash


def day_arrays(day_dir, tokens, ds):
    """Per option: per-second mid, best bid/ask (as of end of second), min/max trade price within second."""
    df = pd.read_parquet(day_dir, columns=COLS)
    df = df[df["instrument_token"].isin(tokens)]
    df["recv"] = to_ist(df["recv"])
    df = df.sort_values(["instrument_token", "recv"])
    day = pd.Timestamp(ds)
    grid = pd.date_range(day + pd.Timedelta("09:20:00"), day + pd.Timedelta("15:25:00"), freq="s")
    out = {}
    for tok, g in df.groupby("instrument_token", sort=False):
        sec = g["recv"].dt.floor("s")
        ok = (g["bid_price_1"] > 0) & (g["ask_price_1"] > g["bid_price_1"])
        trade = (g["volume_traded"].diff() > 0) & (g["last_price"] > 0)
        per = pd.DataFrame({
            "bb": g["bid_price_1"].where(ok).groupby(sec).last(),
            "ba": g["ask_price_1"].where(ok).groupby(sec).last(),
            "tmin": g["last_price"].where(trade).groupby(sec).min(),
            "tmax": g["last_price"].where(trade).groupby(sec).max(),
        }).reindex(grid)
        upd = pd.Series(np.where(per["bb"].notna().values, np.arange(len(per)), np.nan), index=per.index).ffill()
        per["age"] = (np.arange(len(per)) - upd.values)
        per["age"] = per["age"].fillna(1e9)
        per["bb"] = per["bb"].ffill()
        per["ba"] = per["ba"].ffill()
        per["mid"] = (per["bb"] + per["ba"]) / 2
        out[tok] = per
    return grid, out


def main():
    gamma, tau_h = load_params()
    alpha = 1 - 0.5 ** (1 / EWMA_HALFLIFE_S)
    print(f"gamma = {gamma:.4g}, tau_h = {tau_h:g} s, QMAX = {QMAX} lots, ticks k in {sorted({k for _, k in STRATEGIES})}")
    print("fills: OPTIMISTIC (first in queue at our price). costs: NOT included (Oct 11).\n")
    os.makedirs(OUT, exist_ok=True)
    fills_all, books = [], []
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
            grid, per = day_arrays(d, set(opts["instrument_token"]), ds)
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            meta = opts.set_index("instrument_token")
            nday = 0
            for tok, p in per.items():
                mid, bb, ba = p["mid"].values, p["bb"].values, p["ba"].values
                tmin, tmax = p["tmin"].values, p["tmax"].values
                valid_last = np.flatnonzero(~np.isnan(mid))
                if valid_last.size == 0:
                    continue
                mark = mid[valid_last[-1]]
                for strat, k in STRATEGIES:
                    ft, fs, fp, fq, q, cash = run_book(mid, bb, ba, p["age"].values, tmin, tmax, flat_from,
                                                       MODE[strat], k, gamma, tau_h, LOT[inst], QMAX, TICK,
                                                       alpha, MAX_QUOTE_AGE_S)
                    pnl_unit = cash + q * mark
                    books.append({"inst": inst, "date": ds, "token": tok, "strategy": f"{strat}{k}",
                                  "fills": len(ft), "end_inventory": q,
                                  "pnl_rs": pnl_unit * LOT[inst],
                                  "max_abs_inv": int(np.abs(fq).max()) if len(fq) else 0})
                    if len(ft):
                        f = pd.DataFrame({"inst": inst, "date": ds, "token": tok, "strategy": f"{strat}{k}",
                                          "t": ft, "side": fs, "price": fp, "inv_after": fq})
                        ref = mid[ft - 1]                                      # mid our quote was centred on
                        f["spread_capture"] = (ref - fp) * fs * LOT[inst]
                        for h in MARKOUTS:
                            idx = ft + h
                            ok = idx <= len(mid) - 1
                            mo = np.full(len(ft), np.nan)
                            mo[ok] = (mid[idx[ok]] - ref[ok]) * fs[ok] * LOT[inst]
                            f[f"mo_{h}s"] = mo                                 # adverse markout, Rs per lot
                        f["ts"] = grid[ft]
                        f["strike"] = meta.loc[tok, "strike"]
                        f["opt_type"] = meta.loc[tok, "opt_type"]
                        fills_all.append(f)
                nday += 1
            print(f"{inst:9s} {ds}  options {nday:3d}  ({time.time() - t0:5.0f}s)")
    if not books:
        print("no data")
        return
    B = pd.DataFrame(books)
    F = pd.concat(fills_all, ignore_index=True) if fills_all else pd.DataFrame()
    F.to_parquet(os.path.join(OUT, "fills.parquet"), index=False)
    B.to_parquet(os.path.join(OUT, "books.parquet"), index=False)

    days = B.groupby("inst")["date"].nunique()
    rows = []
    for (inst, strat), g in B.groupby(["inst", "strategy"]):
        f = F[(F["inst"] == inst) & (F["strategy"] == strat)] if len(F) else F
        nd = days[inst]
        daily = g.groupby("date")["pnl_rs"].sum()
        r = {"inst": inst, "strategy": strat, "days": nd,
             "fills_per_day": len(f) / nd,
             "pnl_per_day_rs": daily.mean(),
             "pnl_day_sd_rs": daily.std(),
             "winning_days": f"{(daily > 0).sum()}/{nd}",
             "pnl_per_fill_rs": g["pnl_rs"].sum() / max(len(f), 1),
             "max_abs_inventory": int(g["max_abs_inv"].max())}
        r["spread_capture_rs"] = f["spread_capture"].mean() if len(f) else np.nan
        for h in MARKOUTS:
            r[f"markout_{h}s_rs"] = f[f"mo_{h}s"].mean() if len(f) else np.nan
            r[f"markout_{h}s_n"] = int(f[f"mo_{h}s"].notna().sum()) if len(f) else 0
        tot60 = (f["spread_capture"] + f["mo_60s"]).dropna() if len(f) else pd.Series(dtype=float)
        r["total_60s_rs"] = tot60.mean() if len(tot60) else np.nan
        r["bad_fills_60s_pct"] = (tot60 < 0).mean() * 100 if len(tot60) else np.nan
        rows.append(r)
    S = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    S.to_csv(os.path.join(REPORTS, "replay_v1_summary.csv"), index=False)
    print("\nREPLAY v1.1 - per instrument and strategy (Rs, all options summed, before costs, optimistic fills)")
    print(f"{'inst':9s} {'strat':5s} {'fills/day':>9s} {'P&L/day':>10s} {'day sd':>9s} {'win days':>8s} "
          f"{'P&L/fill':>8s} {'spread':>7s} {'adv+1s':>7s} {'adv+5s':>7s} {'adv+30s':>8s} {'adv+60s':>8s} {'tot60s':>7s} {'bad%60s':>7s} {'maxInv':>6s}")
    for _, r in S.iterrows():
        print(f"{r.inst:9s} {r.strategy:5s} {r.fills_per_day:9.0f} {r.pnl_per_day_rs:10.0f} {r.pnl_day_sd_rs:9.0f} "
              f"{r.winning_days:>8s} {r.pnl_per_fill_rs:8.2f} {r.spread_capture_rs:7.2f} {r.markout_1s_rs:7.2f} "
              f"{r.markout_5s_rs:7.2f} {r.markout_30s_rs:8.2f} {r.markout_60s_rs:8.2f} {r.total_60s_rs:7.2f} "
              f"{r.bad_fills_60s_pct:7.1f} {r.max_abs_inventory:6d}")
    print("\nRs per lot per fill:  spread = earned at the fill;  adv+h = mid move after the fill (- = adverse);")
    print("tot60s = spread + adv+60s;  bad%60s = share of fills that lost money after 60 s")
    print("Saved", os.path.join(REPORTS, "replay_v1_summary.csv"), "and", os.path.join(OUT, "fills.parquet"))


if __name__ == "__main__":
    main()
