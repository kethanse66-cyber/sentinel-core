"""SENTINEL - the slow game: do NIFTY / BANKNIFTY options charge more for movement than the index then delivers?

Idea (volatility risk premium): an option price contains a guess of future movement, the implied volatility (IV).
If IV is usually ABOVE the movement that then happens (realized volatility, RV), a seller of options who hedges
away the direction (delta hedge) earns the gap. Edge lasts hours/days, so speed does not matter.

Test, once per trading day, 1-year Dhan minute data (ATM call + ATM put, same strike):
  entry   ENTRY_TIME on day d     : sell 1 lot ATM straddle (call + put), delta-hedge with futures
  exit    ENTRY_TIME next day     : buy it back (one-day hold, so every day is one independent-ish test)
  P&L of a delta-hedged option ~ 1/2 * Gamma * S^2 * (IV^2 * dt - realized variance)        (Rs per unit)
     IV^2 * dt   = the movement we were paid for   (dt = calendar days held / 365, IV at entry)
     realized    = sum of squared log index moves between hedges (every HEDGE_EVERY_MIN min, incl. the overnight gap)
     Gamma*S^2   = 0.637 * S^2 / straddle price    (ATM: straddle = 0.798*S*IV*sqrt(T), gamma = 0.399/(S*IV*sqrt(T)) each)
  costs: 4 option fills (sell C+P, buy back C+P) with costs.py retail charges + HALF_SPREAD_TICKS per fill,
         futures hedging = turnover x FUT_COST_RATE (STT + exchange + stamp + half spread; ASSUMPTION, see below).
THIS IS A THEORETICAL VARIANCE-PREMIUM DIAGNOSTIC, NOT A REALISED TRADING RESULT. A real backtest needs the same
contracts at entry and exit (contract-level data with expiry); the Dhan files here are a rolling ATM series.
Approximations (state them in any write-up): gamma held fixed over the day; IV unchanged at exit (vega P&L ignored -
it averages out over many days but adds noise); lot size = today's for all days; days to expiry inferred from price.
Signal check (no fitting): split days by IV / past-5-day RV, both known at entry - is the premium bigger when IV is
rich vs recent movement? Also first half vs second half of the year (is it stable?).
Output: E:\\sentinel\\reports\\vrp_test.csv (summary), vrp_days.csv (one row per day)
"""
import os
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, LOT, TICK, to_ist
from costs import fill_costs

DHAN = os.path.join(BASE, "dhan")
ENTRY_TIME = "15:15"
HEDGE_EVERY_MIN = 15
HALF_SPREAD_TICKS = 1            # pay 1 tick (Rs 0.05/unit) vs mid on each option fill
FUT_COST_RATE = 0.0004           # ASSUMPTION: Rs cost per Rs of futures turnover (STT on sells ~0.05%/2 avg + exch +
                                 # stamp + ~0.5 pt half spread). Verify STT against the current NSE circular.
MIN_T_DAYS = 1.0                 # skip entries on the option's expiry day (gamma explodes, approximation fails)
YEAR_DAYS = 365.0


def load(inst):
    out = {}
    for kind in ("call", "put"):
        f = os.path.join(DHAN, f"{inst}_ATM_{kind}_1y.parquet")
        if not os.path.exists(f):
            return None
        d = pd.read_parquet(f)
        px = "close" if "close" in d.columns else [c for c in d.columns if c.lower() in ("close", "c")][0]
        d = d.rename(columns={px: "px"})[["timestamp", "spot", "strike", "iv", "px"]]
        out[kind] = d
    m = out["call"].merge(out["put"], on="timestamp", suffixes=("_c", "_p"))
    m["ts"] = to_ist(m["timestamp"])
    m = m[(m["spot_c"] > 0) & (m["px_c"] > 0) & (m["px_p"] > 0) & (m["iv_c"] > 0) & (m["iv_p"] > 0)]
    m = m.rename(columns={"spot_c": "spot"}).sort_values("ts").reset_index(drop=True)
    return m


def day_rows(m, inst):
    lot = LOT[inst]
    m = m.copy()
    m["day"] = m["ts"].dt.strftime("%Y-%m-%d")
    hh = m["ts"].dt.strftime("%H:%M")
    # entry bar per day: last bar at or before ENTRY_TIME with both legs on the same strike
    e = m[(hh <= ENTRY_TIME) & (m["strike_c"] == m["strike_p"])].groupby("day").tail(1).set_index("day")
    days = list(e.index)
    spot = m.set_index("ts")["spot"]
    rows = []
    # past-5-day realized vol (annualised, calendar convention) known at entry
    for i in range(len(days) - 1):
        d0, d1 = days[i], days[i + 1]
        a, b = e.loc[d0], e.loc[d1]
        S, iv = a["spot"], (a["iv_c"] + a["iv_p"]) / 2 / 100
        straddle = a["px_c"] + a["px_p"]
        sqrtT = straddle / (0.798 * S * iv)
        T_days = sqrtT ** 2 * YEAR_DAYS
        dt = (b["ts"] - a["ts"]).total_seconds() / 86400 / YEAR_DAYS
        path = spot[(spot.index >= a["ts"]) & (spot.index <= b["ts"])]
        if len(path) < 30:
            continue
        # hedge points: entry, then every HEDGE_EVERY_MIN minutes (last price at or before that time), then exit.
        # The overnight gap falls inside one hedge interval, so it is counted exactly once.
        grid = pd.date_range(a["ts"], b["ts"], freq=f"{HEDGE_EVERY_MIN}min")
        hp = path.reindex(path.index.union(grid)).ffill().loc[grid]
        hedge = pd.concat([hp, pd.Series([b["spot"]], index=[b["ts"]])])
        hedge = hedge[~hedge.index.duplicated(keep="last")].dropna()
        assert hedge.index[0] == a["ts"] and hedge.index[-1] == b["ts"] and hedge.index.is_monotonic_increasing
        r_h = np.diff(np.log(hedge.values))
        r_1 = np.diff(np.log(path.values))
        rv_h, rv_1 = (r_h ** 2).sum(), (r_1 ** 2).sum()
        gS2 = 0.637 * S ** 2 / straddle
        gross_unit = 0.5 * gS2 * (iv ** 2 * dt - rv_h)
        gamma = 0.637 / straddle                                           # straddle gamma per unit
        fut_turnover = (gamma * np.abs(np.diff(hedge.values)) * hedge.values[1:]).sum()   # Rs per unit of straddle
        # the Dhan files are a rolling ATM series, so the exact contracts sold are not in the file the next day.
        # Costs are charged on the ENTRY premiums for both legs (exit premium ~ same minus one day of theta).
        opt_px = np.array([a["px_c"], a["px_p"], a["px_c"], a["px_p"]])
        sides = np.array([-1, -1, 1, 1])
        opt_cost = fill_costs(opt_px, sides, lot, "retail")["total"].sum() + 4 * HALF_SPREAD_TICKS * TICK * lot
        rows.append({"inst": inst, "day": d0, "spot": S, "iv": iv * 100, "straddle": straddle, "T_days": T_days,
                     "held_days": dt * YEAR_DAYS, "paid_var": iv ** 2 * dt, "real_var": rv_h, "real_var_1m": rv_1,
                     "gross_rs": gross_unit * lot, "opt_cost_rs": opt_cost,
                     "hedge_cost_rs": fut_turnover * FUT_COST_RATE * lot,
                     "day_ret_abs_pct": abs(np.log(b["spot"] / S)) * 100})
    D = pd.DataFrame(rows)
    if D.empty:
        return D
    D["net_rs"] = D["gross_rs"] - D["opt_cost_rs"] - D["hedge_cost_rs"]
    # annualised (calendar) realized vol of the PREVIOUS 5 holds - known at entry, no look-ahead
    D["rv_past5"] = np.sqrt(D["real_var"].shift(1).rolling(5).sum() / D["held_days"].shift(1).rolling(5).sum() * YEAR_DAYS) * 100
    D["iv_over_rv5"] = D["iv"] / D["rv_past5"]
    D["rv_ann"] = np.sqrt(D["real_var"] / (D["held_days"] / YEAR_DAYS)) * 100
    return D


def summary(D, label):
    x = D["net_rs"]
    eq = x.cumsum()
    return {"group": label, "days": len(D), "iv_mean": D["iv"].mean(), "rv_mean": D["rv_ann"].mean(),
            "iv_above_rv_pct": (D["iv"] > D["rv_ann"]).mean() * 100, "gross_per_day": D["gross_rs"].mean(),
            "costs_per_day": (D["opt_cost_rs"] + D["hedge_cost_rs"]).mean(), "net_per_day": x.mean(),
            "plus_days_pct": (x > 0).mean() * 100, "worst_day": x.min(), "best_day": x.max(),
            "total": x.sum(), "sharpe_ann": x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan,
            "max_drawdown": (eq - eq.cummax()).min()}


def main():
    allrows, out = [], []
    for inst in LOT:
        m = load(inst)
        if m is None:
            print(f"{inst}: Dhan files not found in {DHAN}")
            continue
        D = day_rows(m, inst)
        D = D[D["T_days"] >= MIN_T_DAYS]
        if D.empty:
            continue
        allrows.append(D)
        print(f"\n===== {inst.upper()}: short 1-lot ATM straddle, delta-hedged, held {ENTRY_TIME} -> {ENTRY_TIME} next day "
              f"({D['day'].min()} to {D['day'].max()}), Rs per lot per day =====")
        print(f"{'group':28s} {'days':>5s} {'IV':>6s} {'RV':>6s} {'IV>RV':>6s} {'gross':>8s} {'costs':>7s} {'net':>8s} "
              f"{'+days':>6s} {'worst':>8s} {'total':>10s} {'Sharpe':>6s} {'max DD':>9s}")
        mid_day = D["day"].iloc[len(D) // 2]
        half = D["day"] < mid_day
        groups = [("all days", D), (f"before {mid_day}", D[half]), (f"from {mid_day}", D[~half])]
        q = D["iv_over_rv5"]
        lo, hi = q.quantile([1 / 3, 2 / 3])
        groups += [("IV cheap vs past RV (low 1/3)", D[q <= lo]), ("IV middle 1/3", D[(q > lo) & (q <= hi)]),
                   ("IV rich vs past RV (top 1/3)", D[q > hi])]
        for label, g in groups:
            if len(g) < 5:
                continue
            s = summary(g, label); s["inst"] = inst; out.append(s)
            print(f"{label:28s} {s['days']:5d} {s['iv_mean']:6.1f} {s['rv_mean']:6.1f} {s['iv_above_rv_pct']:5.0f}% "
                  f"{s['gross_per_day']:+8.0f} {s['costs_per_day']:7.0f} {s['net_per_day']:+8.0f} {s['plus_days_pct']:5.0f}% "
                  f"{s['worst_day']:+8.0f} {s['total']:+10.0f} {s['sharpe_ann']:6.2f} {s['max_drawdown']:+9.0f}")
        print("cost sensitivity (all days, net per day):", "  ".join(
            f"{lbl} {(D['gross_rs'] - D['opt_cost_rs'] - extra * 4 * TICK * LOT[inst] - D['hedge_cost_rs'] * k).mean():+.0f}"
            for lbl, k, extra in [("cheap hedge x0.5", 0.5, 0), ("base", 1, 0), ("hedge x2", 2, 0),
                                  ("hedge x2 + 1 more tick/fill", 2, 1)]))
        print(f"sanity: median IV {D['iv'].median():.1f} (should look like NIFTY/BANKNIFTY vol in %, ~10-20), "
              f"median inferred days to expiry {D['T_days'].median():.1f}")
        w = D.nsmallest(3, "net_rs")
        print("worst days: " + "; ".join(f"{r.day} {r.net_rs:+.0f} (index moved {r.day_ret_abs_pct:.1f}%)" for r in w.itertuples()))
    if not allrows:
        return
    os.makedirs(REPORTS, exist_ok=True)
    pd.concat(allrows).to_csv(os.path.join(REPORTS, "vrp_days.csv"), index=False)
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "vrp_test.csv"), index=False)
    print("\nIV / RV in volatility points (annualised, calendar days). gross = 1/2 x gamma x S^2 x (paid - realized variance).")
    print("Sharpe = net per day / std x sqrt(252). worst / max DD show the tail risk of selling options.")
    print("Saved", os.path.join(REPORTS, "vrp_test.csv"), "and vrp_days.csv")


if __name__ == "__main__":
    main()
