"""SENTINEL Oct 12 (extra) - the speed test: how much of the loss is just being slow?

Same strategies, same data, same fill rule as replay.py; only the decision LATENCY changes.
  latency L = the quote that is live during second s was computed from the book at the end of second s - L.
  L = 1  : what replay.py / queue_model.py do (we react one second late)                      <- baseline
  L = 2,3,5 : slower
  L = 0  : ORACLE upper bound - the quote already knows the end-of-second book of the second it is live in.
           With 1-second snapshots this is "faster than possible" (it even knows moves later in that same
           second), so read it as the best case, not as an achievable speed.

Fills: optimistic (first in the queue at our price), exactly as replay.py, so only speed differs.
Scored per fill, Rs per lot (+ = good for us):
  total_60s = (mid 60 s after the fill - our price) * side * lot      (does not depend on any reference mid)
  net_60s   = total_60s - NSE costs (member, no brokerage; costs.py)
Output: E:\\sentinel\\reports\\speed_test.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, MAX_QUOTE_AGE_S, FLATTEN_FROM, day_arrays
from costs import fill_costs

LATENCIES = (0, 1, 2, 3, 5)
STRATS = (("T0", 0), ("T1", 1))           # quote at the touch / one tick behind it
H = 60


@njit(cache=True)
def run_lat(mid, bb, ba, age, tmin, tmax, flat_from, k, lot, qmax, tick, max_age, L):
    n = mid.shape[0]
    f_t = np.empty(n * 2, np.int64); f_side = np.empty(n * 2, np.int64); f_px = np.empty(n * 2, np.float64)
    nf = 0
    q = 0
    for s in range(max(L, 1), n):
        i = s - L                                     # information the quote is based on
        if np.isnan(mid[i]) or np.isnan(bb[i]) or np.isnan(ba[i]) or age[i] > max_age:
            continue
        bid = np.floor((bb[i] - k * tick) / tick + 1e-9) * tick
        ask = np.ceil((ba[i] + k * tick) / tick - 1e-9) * tick
        if bid > ba[i] - tick:
            bid = ba[i] - tick
        if ask < bb[i] + tick:
            ask = bb[i] + tick
        quote_bid = q < qmax
        quote_ask = q > -qmax
        if i >= flat_from:                            # same rule as replay.py: decided on the information second
            quote_bid = q < 0
            quote_ask = q > 0
        if quote_bid and bid > 0:
            hit = (not np.isnan(tmin[s]) and tmin[s] <= bid + 1e-9) or (not np.isnan(ba[s]) and ba[s] <= bid + 1e-9)
            if hit:
                q += 1
                f_t[nf] = s; f_side[nf] = 1; f_px[nf] = bid; nf += 1
        if quote_ask:
            hit = (not np.isnan(tmax[s]) and tmax[s] >= ask - 1e-9) or (not np.isnan(bb[s]) and bb[s] >= ask - 1e-9)
            if hit:
                q -= 1
                f_t[nf] = s; f_side[nf] = -1; f_px[nf] = ask; nf += 1
    return f_t[:nf], f_side[:nf], f_px[:nf]


def main():
    t0 = time.time()
    acc = {}                                          # (inst, strat, L) -> [fills, sum total, sum net, n]
    days = {}
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        if not os.path.exists(os.path.join(root, "token_map.parquet")):
            continue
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
            days.setdefault(inst, set()).add(ds)
            for tok, p in per.items():
                mid, bb, ba = p["mid"].values, p["bb"].values, p["ba"].values
                for name, k in STRATS:
                    for L in LATENCIES:
                        ft, fs, fp = run_lat(mid, bb, ba, p["age"].values, p["tmin"].values, p["tmax"].values,
                                             flat_from, k, LOT[inst], QMAX, TICK, MAX_QUOTE_AGE_S, L)
                        a = acc.setdefault((inst, name, L), [0, 0.0, 0.0, 0])
                        a[0] += len(ft)
                        ok = ft + H < len(mid)
                        if ok.any():
                            fut = mid[ft[ok] + H]
                            good = ~np.isnan(fut)
                            tot = (fut[good] - fp[ok][good]) * fs[ok][good] * LOT[inst]
                            cost = fill_costs(fp[ok][good], fs[ok][good], LOT[inst], "member")["total"]
                            a[1] += tot.sum(); a[2] += (tot - cost).sum(); a[3] += good.sum()
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    rows = []
    for (inst, name, L), a in acc.items():
        nd = len(days[inst])
        tot = a[1] / max(a[3], 1); net = a[2] / max(a[3], 1)
        rows.append({"inst": inst, "strategy": name, "latency_s": L, "days": nd, "fills_per_day": a[0] / nd,
                     "total_60s_rs_per_fill": tot, "net_60s_rs_per_fill": net,
                     "net_per_day_rs": net * a[3] / nd})
    S = pd.DataFrame(rows).sort_values(["inst", "strategy", "latency_s"])
    os.makedirs(REPORTS, exist_ok=True)
    S.to_csv(os.path.join(REPORTS, "speed_test.csv"), index=False)
    print("\nSPEED TEST - same strategy and data, only the reaction delay changes (optimistic fills, Rs per lot)")
    print(f"{'inst':9s} {'strat':5s} {'delay':>6s} {'fills/day':>9s} {'per fill, before costs':>23s} {'per fill, after costs':>22s} {'per day, after costs':>21s}")
    for _, r in S.iterrows():
        tag = "  <- oracle (best case)" if r.latency_s == 0 else ("  <- today's replay" if r.latency_s == 1 else "")
        print(f"{r.inst:9s} {r.strategy:5s} {int(r.latency_s):5d}s {r.fills_per_day:9.0f} {r.total_60s_rs_per_fill:23.2f} "
              f"{r.net_60s_rs_per_fill:22.2f} {r.net_per_day_rs:21.0f}{tag}")
    print("\nper fill = (mid 60 s later - our price) x side x lot; costs = STT, exchange, stamp, SEBI, GST (no brokerage)")
    print("Saved", os.path.join(REPORTS, "speed_test.csv"))


if __name__ == "__main__":
    main()
