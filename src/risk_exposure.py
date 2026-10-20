"""SENTINEL Oct 20, step 1: how big do the PORTFOLIO Greeks of frozen strategy D get, with no portfolio limits?

Today D only limits lots per option (QMAX = 5). This measures what that adds up to across all quoted options.
For every development day: replay frozen D (proportional queue, no sniper) on every option, take its inventory
each minute, and combine with that minute's Black-76 Greeks (from the iv.parquet snapshots, iv_mid):
  delta_units = sum q x lot x dPrice/dF           (index units; Rs per 1-point index move)
  delta_1pct  = delta_units x F x 1%              (Rs P&L if the index moves 1%)
  gamma_1pct  = 0.5 x sum q x lot x Gamma x (F x 1%)^2   (extra Rs from a 1% move through gamma)
  vega_1pt    = sum q x lot x Vega / 100          (Rs P&L if implied vol rises 1 vol point)
  strikes     = number of options with open inventory
Per day: max and 95th percentile of |exposure| over the minutes; across days: the distribution.
These numbers are what the limits in risk.py will be set against. Nothing in D is changed.
Output: E:\\sentinel\\reports\\risk_exposure_minutes.csv (every minute), risk_exposure.csv (per day)
"""
import glob, os, time
import numpy as np
import pandas as pd
from scipy.special import ndtr
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from robustness_d import run_ds, STALE_RS, STRESS_P, STRESS_W
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY

SCEN_PROP = 1
F_TOL = 0.01           # minutes where option forwards differ by >= 1% are dropped (and counted)
FFILL_MAX = 5          # minutes a missing IV / forward may be carried forward


def greeks(F, K, T, sig, D, call):
    """Black-76 delta (dP/dF), gamma (d2P/dF2), vega (dP/dsigma, per 1.00 vol)."""
    sT = sig * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT * sT) / sT
        pdf = np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi)
        delta = np.where(call, D * ndtr(d1), -D * ndtr(-d1))
        gamma = D * pdf / (F * sT)
        vega = D * F * pdf * np.sqrt(T)
    return delta, gamma, vega


def main():
    t0 = time.time()
    mins, daily = [], []
    miss = {"pos_minutes": 0, "no_greek": 0, "opt_no_feat": 0, "opt_no_iv": 0, "opt_total": 0,
            "bad_fwd_min": 0, "all_min": 0, "bad_fwd_days": []}
    fdisp = []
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
            iv = pd.read_parquet(ivp, columns=["ts", "instrument_token", "opt_type", "strike", "T", "D", "F", "iv_mid"])
            iv["ts"] = pd.to_datetime(iv["ts"])
            iv = iv[(iv["ts"] >= grid[0]) & (iv["ts"] <= grid[-1])].sort_values("ts")
            # carry last good vol / forward forward for at most FFILL_MAX minutes, never longer
            iv["iv_mid"] = iv.groupby("instrument_token")["iv_mid"].ffill(limit=FFILL_MAX)
            iv["F"] = iv.groupby("instrument_token")["F"].ffill(limit=FFILL_MAX)
            iv["sec"] = ((iv["ts"] - grid[0]).dt.total_seconds()).astype(int)
            assert (iv["sec"] % 60 == 0).all() and iv["sec"].between(0, n - 1).all(), f"IV snapshots off the minute grid {inst} {ds}"
            pos = []
            for tok, a in per.items():
                if not np.isfinite(a["mid"]).any():
                    continue
                miss["opt_total"] += 1
                if tok not in Fg:                       # same option universe as every earlier D result
                    miss["opt_no_feat"] += 1
                    continue
                g = Fg[tok].set_index("t")
                lag0 = np.nan_to_num(g["stale_lag"].reindex(range(n)).values * lot, nan=0.0)
                ps0 = np.nan_to_num(g["p_stressed"].reindex(range(n)).values, nan=0.0)
                ft, fs, fp, q, cash = run_ds(a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                                             a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S,
                                             lag0 <= -STALE_RS, lag0 >= STALE_RS,
                                             np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64), SCEN_PROP)
                if len(ft) == 0:
                    continue
                inv = np.zeros(n, np.int64)
                np.add.at(inv, ft, fs)
                inv = np.cumsum(inv)                                                  # inventory at each second
                v = iv[iv["instrument_token"] == tok]
                if v.empty:
                    miss["opt_no_iv"] += 1
                    continue
                pos.append(pd.DataFrame({"ts": v["ts"].values, "tok": tok, "q": inv[v["sec"].values],
                                         "call": (v["opt_type"] == "CE").values, "K": v["strike"].astype(float).values,
                                         "T": v["T"].values, "D": v["D"].values, "F": v["F"].values,
                                         "sig": v["iv_mid"].values}))
            if not pos:
                continue
            P = pd.concat(pos, ignore_index=True)
            P = P[P["q"] != 0]
            miss["pos_minutes"] += len(P)
            ok = (np.isfinite(P["sig"]) & (P["sig"] > 0) & np.isfinite(P["F"]) & (P["F"] > 0) & np.isfinite(P["K"])
                  & (P["K"] > 0) & np.isfinite(P["T"]) & (P["T"] > 0) & np.isfinite(P["D"]) & (P["D"] > 0))
            miss["no_greek"] += int((~ok).sum())
            P = P[ok].copy()
            dl, gm, vg = greeks(P["F"].values, P["K"].values, np.maximum(P["T"].values, 1e-6), P["sig"].values,
                                P["D"].values, P["call"].values)
            P["d_units"] = P["q"] * lot * dl
            P["g_units"] = P["q"] * lot * gm
            P["v_units"] = P["q"] * lot * vg / 100.0
            fdm = P.groupby("ts")["F"].transform(lambda x: (x.max() - x.min()) / x.median())
            bad = fdm >= F_TOL
            miss["bad_fwd_min"] += int(P.loc[bad, "ts"].nunique()); miss["all_min"] += int(P["ts"].nunique())
            if bad.any():
                miss["bad_fwd_days"].append(f"{inst} {ds} ({P.loc[bad, 'ts'].nunique()} min, max {fdm.max():.2%})")
            P = P[~bad]
            if P.empty:
                continue
            M = P.groupby("ts").agg(delta_units=("d_units", "sum"), gamma_units=("g_units", "sum"),
                                    vega_1pt=("v_units", "sum"), F=("F", "median"), strikes=("tok", "nunique"),
                                    gross_lots=("q", lambda x: np.abs(x).sum())).reset_index()
            M["delta_1pct"] = M["delta_units"] * M["F"] * 0.01
            M["gamma_1pct"] = 0.5 * M["gamma_units"] * (M["F"] * 0.01) ** 2
            # 1% move scenario, first + second order, both directions; keep the worse one
            M["move_1pct_worst"] = np.minimum(M["delta_1pct"] + M["gamma_1pct"], -M["delta_1pct"] + M["gamma_1pct"])
            M["loss_1pct"] = np.maximum(-M["move_1pct_worst"], 0.0)       # Rs LOST on the worse 1% move (0 if both gain)
            fd = P.groupby("ts")["F"].agg(lambda x: (x.max() - x.min()) / x.median())
            fdisp.append(fd.max())
            M["inst"] = inst; M["date"] = ds
            mins.append(M)
            r = {"inst": inst, "date": ds, "minutes": len(M)}
            for col in ("delta_units", "delta_1pct", "gamma_1pct", "loss_1pct", "vega_1pt", "strikes", "gross_lots"):
                x = M[col].abs()
                r[f"max_{col}"] = x.max(); r[f"p95_{col}"] = x.quantile(0.95)
            daily.append(r)
            print(f"{inst:9s} {ds}  max |delta| {r['max_delta_units']:9.0f} units  max |vega| Rs {r['max_vega_1pt']:9.0f}"
                  f"/vol pt  ({time.time() - t0:4.0f}s)")
    if not daily:
        raise SystemExit("no development days with features and IV found")
    os.makedirs(REPORTS, exist_ok=True)
    pd.concat(mins).to_csv(os.path.join(REPORTS, "risk_exposure_minutes.csv"), index=False)
    Dd = pd.DataFrame(daily)
    Dd.to_csv(os.path.join(REPORTS, "risk_exposure.csv"), index=False)
    print("\nPORTFOLIO EXPOSURE OF FROZEN D (no portfolio limits) - per-day max, then median / 90th pct / max across days")
    print(f"{'inst':9s} {'measure':28s} {'median day':>12s} {'p90 day':>12s} {'worst day':>12s}")
    labels = {"max_delta_units": "|delta| index units", "max_delta_1pct": "|Rs| if index moves 1%",
              "max_gamma_1pct": "|Rs| gamma on a 1% move", "max_loss_1pct": "Rs LOSS on worse 1% move",
              "max_vega_1pt": "|Rs| per 1 vol point",
              "max_strikes": "options with open inventory", "max_gross_lots": "gross open lots"}
    for inst, g in Dd.groupby("inst"):
        for col, lab in labels.items():
            print(f"{inst:9s} {lab:28s} {g[col].median():12.0f} {g[col].quantile(0.9):12.0f} {g[col].max():12.0f}")
    print(f"\nGreeks unavailable for {miss['no_greek']:,} of {miss['pos_minutes']:,} position-minutes "
          f"({miss['no_greek'] / max(miss['pos_minutes'], 1):.1%}) - those minutes are left out, not set to zero.")
    print("Inventory sampled at build_iv's common 1-minute snapshot grid (same timestamps for every option);")
    print(f"exposure between snapshots is not seen. IV/forward carried forward at most {FFILL_MAX} min.")
    print(f"options: {miss['opt_total']:,} option-days with data; {miss['opt_no_feat']:,} without features "
          f"(excluded, as in all D results); {miss['opt_no_iv']:,} without IV snapshots.")
    if fdisp:
        print(f"forward dispersion: {miss['bad_fwd_min']:,} of {miss['all_min']:,} position-minutes dropped because option "
              f"forwards differed by >= {F_TOL:.0%} (cannot sum deltas there).")
        for x in miss["bad_fwd_days"]:
            print("   dropped:", x)
    print("Saved", os.path.join(REPORTS, "risk_exposure.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
