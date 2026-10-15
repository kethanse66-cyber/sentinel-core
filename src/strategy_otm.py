"""SENTINEL Oct 15 (extra) - is there a niche where even a slow market maker earns? Far OTM options only.

Idea: a cheap far-OTM option has a large tick relative to its price (wide spread in %), and moves little when the
index jumps (small delta), so a faster trader has little to take from a stale quote. Such an edge would also be too
small for large firms to bother with. Development days only; nothing here is tuned on test days.

Universe gate, checked when each quote is set (per second, features file): quote only while |delta| < D_MAX
(unknown delta = no quote). A resting quote can still fill in the next second if delta just left the band -
that is the exposure before a cancel arrives; the share of such fills is reported. Every eligible development day
gets a row for every setting, with zeros when nothing qualified, so averages and positive-day counts are fair.
Strategies on that universe: T0 (quote at touch) and the frozen D (stale 10 + stress p>=0.5 +2 ticks).
PRIMARY (fixed before running): D, D_MAX = 0.15. Rows for 0.10 and 0.25 are shown for context only.
Costs, two schemes:
  member  - exchange/STT/stamp/SEBI/GST, no brokerage (a trading member / prop desk)
  retail  - plus Rs 20 brokerage per executed order + GST, 1 lot per order (what an individual pays)
CANDIDATE rule (fixed before running), per instrument: PRIMARY net/day > 0 under the stated cost scheme AND
positive on at least 2/3 of development days. A candidate is then frozen and judged only on Oct 16+ days.
Output: E:\\sentinel\\reports\\strategy_otm.csv, strategy_otm_daily.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import run_d, DEV_LAST_DAY

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2
D_MAXES = (0.10, 0.15, 0.25)
PRIMARY = ("D", 0.15)
H = 60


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
            Fg = dict(tuple(pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed", "delta"]).groupby("token")))
            acc = {(st, dm): {"fills": 0, "gross": 0.0, "cost_member": 0.0, "cost_retail": 0.0, "spread": 0.0,
                              "markout": 0.0, "n60": 0, "px_sum": 0.0, "options": 0, "fills_outside_band": 0,
                              "fills_risk_unknown": 0, "end_lots": 0}
                   for st in ("T0", "D") for dm in D_MAXES}               # every eligible day gets a row, even with 0 fills
            for tok, a in per.items():
                valid = np.flatnonzero(~np.isnan(a["mid"]))
                if valid.size == 0 or tok not in Fg:
                    continue
                mark = a["mid"][valid[-1]]
                g = Fg[tok].set_index("t")
                lag_raw = g["stale_lag"].reindex(range(n)).values * lot
                ps_raw = g["p_stressed"].reindex(range(n)).values
                lag0 = np.nan_to_num(lag_raw, nan=0.0)                     # unknown -> rule cannot fire (frozen D fallback)
                ps0 = np.nan_to_num(ps_raw, nan=0.0)
                risk_unknown = ~(np.isfinite(lag_raw) & np.isfinite(ps_raw))
                dl = np.abs(g["delta"].reindex(range(n)).values)
                args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                        a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
                for dmax in D_MAXES:
                    off = ~(np.isfinite(dl) & (dl < dmax))                  # outside the far-OTM universe -> no quote
                    if off.all():
                        continue                                          # option never in the band: contributes zero
                    for strat in ("T0", "D"):
                        if strat == "T0":
                            pb, pa, wd = off, off, np.zeros(n, np.int64)
                        else:
                            pb = off | (lag0 <= -STALE_RS); pa = off | (lag0 >= STALE_RS)
                            wd = np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64)
                        ft, fs, fp, q, cash = run_d(*args, pb, pa, wd)
                        A = acc[(strat, dmax)]
                        A["options"] += 1
                        A["end_lots"] += abs(q)
                        A["fills"] += len(ft)
                        A["gross"] += (cash + q * mark) * lot
                        if len(ft):
                            A["cost_member"] += fill_costs(fp, fs, lot, "member")["total"].sum()
                            A["cost_retail"] += fill_costs(fp, fs, lot, "retail")["total"].sum()
                            A["px_sum"] += fp.sum()
                            # gate is checked when the quote is set (second ft-1); a fill in second ft can land after
                            # delta has left the band - the exposure before a cancel would arrive. Counted here.
                            A["fills_outside_band"] += int(off[ft].sum())
                            A["fills_risk_unknown"] += int(risk_unknown[ft - 1].sum())
                            mid = a["mid"]; ref = mid[ft - 1]; fut = mid[np.minimum(ft + H, n - 1)]
                            good = (ft + H < n) & np.isfinite(ref) & np.isfinite(fut)
                            A["spread"] += ((ref - fp) * fs * lot)[good].sum()
                            A["markout"] += ((fut - ref) * fs * lot)[good].sum()
                            A["n60"] += int(good.sum())
            for (strat, dmax), A in acc.items():
                daily.append({"inst": inst, "date": ds, "strategy": strat, "delta_max": dmax, **A,
                              "net_member": A["gross"] - A["cost_member"], "net_retail": A["gross"] - A["cost_retail"]})
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not daily:
        raise SystemExit("no development days found")
    D = pd.DataFrame(daily)
    os.makedirs(REPORTS, exist_ok=True)
    D.to_csv(os.path.join(REPORTS, "strategy_otm_daily.csv"), index=False)
    rows = []
    print("\nFAR-OTM ONLY, development days, Rs per day (all far-OTM options together, 1 lot each)")
    print(f"{'inst':9s} {'strat':5s} {'|delta|<':>8s} {'fills/d':>8s} {'avg px':>7s} {'spread/fill':>11s} {'markout/fill':>12s} "
          f"{'member/day':>11s} {'+days':>6s} {'retail/day':>11s} {'+days':>6s}")
    for (inst, strat, dmax), g in D.groupby(["inst", "strategy", "delta_max"]):
        nd = g["date"].nunique(); nn = max(g["n60"].sum(), 1)
        r = {"inst": inst, "strategy": strat, "delta_max": dmax, "days": nd, "fills_per_day": g["fills"].mean(),
             "avg_fill_price": g["px_sum"].sum() / max(g["fills"].sum(), 1),
             "spread_per_fill_before_costs": g["spread"].sum() / nn, "markout60_per_fill": g["markout"].sum() / nn,
             "member_net_per_day": g["net_member"].mean(), "member_plus_days": int((g["net_member"] > 0).sum()),
             "retail_net_per_day": g["net_retail"].mean(), "retail_plus_days": int((g["net_retail"] > 0).sum()),
             "no_fill_days": int((g["fills"] == 0).sum()), "fills_60s_scored": int(g["n60"].sum()),
             "fills_outside_band_pct": g["fills_outside_band"].sum() / max(g["fills"].sum(), 1) * 100,
             "fills_risk_unknown_pct": g["fills_risk_unknown"].sum() / max(g["fills"].sum(), 1) * 100,
             "end_lots_per_day": g["end_lots"].mean()}
        rows.append(r)
        tag = "  <- PRIMARY" if (strat, dmax) == PRIMARY else ""
        print(f"{inst:9s} {strat:5s} {dmax:8.2f} {r['fills_per_day']:8.0f} {r['avg_fill_price']:7.2f} "
              f"{r['spread_per_fill_before_costs']:+11.2f} {r['markout60_per_fill']:+12.2f} {r['member_net_per_day']:+11.0f} "
              f"{r['member_plus_days']:3d}/{nd:<2d} {r['retail_net_per_day']:+11.0f} {r['retail_plus_days']:3d}/{nd:<2d}{tag}")
    S = pd.DataFrame(rows)
    print("\nchecks per row: eligible days / days with no fill / fills scored at 60 s / fills after delta left band / "
          "fills with a risk feature unknown / leftover lots per day")
    for _, r in S.iterrows():
        print(f"  {r.inst:9s} {r.strategy:3s} {r.delta_max:.2f}: {r.days} / {r.no_fill_days} / {r.fills_60s_scored:,} / "
              f"{r.fills_outside_band_pct:.1f}% / {r.fills_risk_unknown_pct:.1f}% / {r.end_lots_per_day:.0f}")
    S.to_csv(os.path.join(REPORTS, "strategy_otm.csv"), index=False)
    print("\n================ CANDIDATE CHECK (rule fixed before running) ================")
    for inst, g in S[(S["strategy"] == PRIMARY[0]) & (S["delta_max"] == PRIMARY[1])].groupby("inst"):
        r = g.iloc[0]
        for scheme in ("member", "retail"):
            ok = r[f"{scheme}_net_per_day"] > 0 and r[f"{scheme}_plus_days"] >= np.ceil(2 / 3 * r["days"])
            print(f"{inst:9s} {scheme:7s}: net/day {r[f'{scheme}_net_per_day']:+.0f}, positive {r[f'{scheme}_plus_days']}/{r['days']} days "
                  f"-> {'CANDIDATE: freeze it and judge on Oct 16+ only' if ok else 'not a candidate'}")
    print("\nSpread/markout per fill are before costs. Same idealisations as D: instant pulls, queue model, mid marks.")
    print("Saved", os.path.join(REPORTS, "strategy_otm.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
