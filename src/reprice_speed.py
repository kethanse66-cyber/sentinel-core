"""SENTINEL Oct 12 (extra) - Test B: how fast do NIFTY / BANKNIFTY options reprice after the index jumps?

Event  = the index moves sharply: |2-second index return| in the top JUMP_PCT % of all seconds (per instrument),
         at least GAP_S seconds after the previous event (so one move is counted once).
For every option with a live book and a known delta at the jump second, measure:
  reaction_s   = seconds until the option's mid price first changes (from stale_secs in the features file;
                 censored at MAX_WAIT_S if it never moves)
  stale_rs_lot = Rs per lot the quote is behind at the jump second (|stale_lag| x lot size) - what a fast
                 trader can take from a quote that has not moved yet
Broken down by moneyness (|delta|), call/put, expiry day vs other days, and time of day.
A slow-to-reprice bucket is exactly where a market maker gets picked off.

Input : C:\\quant-data\\sentinel\\toxicity\\<inst>\\date=<day>\\features.parquet  (toxicity_features.py)
Output: E:\\sentinel\\reports\\reprice_speed.csv and reprice_speed_events.parquet
"""
import glob, os
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE
from toxicity_features import OUT, grid_for

JUMP_PCT = 0.5          # top 0.5% of 2-second index moves
GAP_S = 10
MAX_WAIT_S = 30


def is_expiry(inst, ds, tm):
    """Day is an expiry day if any option logged that day expires that day (from the token map)."""
    e = pd.to_datetime(tm.loc[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"]), "expiry"], errors="coerce")
    return bool((e.dt.strftime("%Y-%m-%d") == ds).any())


def main():
    events = []
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm_path = os.path.join(root, "token_map.parquet")
        if not os.path.exists(tm_path):
            continue
        tm = pd.read_parquet(tm_path)
        tm["date"] = tm["date"].astype(str).str[:10]
        files = sorted(glob.glob(os.path.join(OUT, inst, "date=*", "features.parquet")))
        if not files:
            continue
        # pass 1: the jump threshold from all days of this instrument
        allret = []
        for f in files:
            F = pd.read_parquet(f, columns=["t", "spot_ret_2s"]).drop_duplicates("t")
            allret.append(F["spot_ret_2s"].abs().dropna().values)
        thr = max(np.percentile(np.concatenate(allret), 100 - JUMP_PCT), 1.0)   # at least 1 bp
        print(f"{inst.upper()}: jump = |index move over 2 s| >= {thr:.2f} bp (top {JUMP_PCT}% of seconds)")
        for f in files:
            ds = f.split("date=")[-1].split(os.sep)[0]
            if (inst, ds) in EXCLUDE:
                continue
            F = pd.read_parquet(f, columns=["token", "t", "spot_ret_2s", "stale_secs", "stale_lag", "delta"])
            meta = tm[tm["date"] == ds].drop_duplicates("instrument_token").set_index("instrument_token")
            expiry = is_expiry(inst, ds, tm)
            grid = grid_for(ds)
            sp = F.drop_duplicates("t").set_index("t")["spot_ret_2s"].abs()
            cand = sp[sp >= thr].index.values
            ev, last = [], -10 ** 9
            for t in cand:
                if t - last >= GAP_S:
                    ev.append(t)
                    last = t
            if not ev:
                continue
            for tok, g in F.groupby("token"):
                g = g.set_index("t").sort_index()
                ss = g["stale_secs"].reindex(range(len(grid))).values
                sl = g["stale_lag"].reindex(range(len(grid))).values
                de = g["delta"].reindex(range(len(grid))).values
                for t in ev:
                    if t >= len(ss) or np.isnan(ss[t]) or np.isnan(de[t]):
                        continue
                    # reaction: first second s >= t where the mid changed (stale_secs back to 0)
                    win = ss[t: t + MAX_WAIT_S + 1]
                    hit = np.flatnonzero(win == 0)
                    reaction = float(hit[0]) if len(hit) else float(MAX_WAIT_S)
                    events.append({"inst": inst, "date": ds, "token": tok, "t": t,
                                   "time": grid[t].strftime("%H:%M:%S"),
                                   "opt_type": meta["opt_type"].get(tok, "?"), "abs_delta": abs(de[t]),
                                   "expiry_day": expiry, "reaction_s": reaction, "censored": not len(hit),
                                   "stale_rs_lot": abs(sl[t]) * LOT[inst] if not np.isnan(sl[t]) else np.nan,
                                   "jump_bp": float(F.loc[F["t"] == t, "spot_ret_2s"].iloc[0])})
    if not events:
        print("no events")
        return
    E = pd.DataFrame(events)
    E["moneyness"] = pd.cut(E["abs_delta"], [0, 0.15, 0.35, 0.65, 1.01], labels=["far OTM (<0.15)", "OTM (0.15-0.35)", "ATM (0.35-0.65)", "ITM (>0.65)"])
    hh = pd.to_datetime(E["time"], format="%H:%M:%S").dt.hour * 60 + pd.to_datetime(E["time"], format="%H:%M:%S").dt.minute
    E["session"] = pd.cut(hh, [0, 600, 840, 2000], labels=["open 9:20-10:00", "mid 10:00-14:00", "close 14:00-15:25"])
    os.makedirs(REPORTS, exist_ok=True)
    E.to_parquet(os.path.join(REPORTS, "reprice_speed_events.parquet"), index=False)

    def summarise(g):
        return pd.Series({"cases": len(g), "median_reaction_s": g["reaction_s"].median(),
                          "still_stale_after_1s_pct": (g["reaction_s"] > 1).mean() * 100,
                          "after_2s_pct": (g["reaction_s"] > 2).mean() * 100,
                          "after_5s_pct": (g["reaction_s"] > 5).mean() * 100,
                          "stale_rs_per_lot": g["stale_rs_lot"].median()})
    out = []
    print(f"\n{'inst':9s} {'by':10s} {'group':20s} {'cases':>6s} {'median':>7s} {'stale >1s':>9s} {'>2s':>6s} {'>5s':>6s} {'Rs/lot behind':>13s}")
    for inst, gi in E.groupby("inst"):
        for by in ("all", "moneyness", "opt_type", "expiry_day", "session"):
            groups = [("all", gi)] if by == "all" else list(gi.groupby(by, observed=True))
            for key, g in groups:
                s = summarise(g)
                out.append({"inst": inst, "by": by, "group": str(key), **s.to_dict()})
                print(f"{inst:9s} {by:10s} {str(key):20s} {int(s.cases):6d} {s.median_reaction_s:6.1f}s {s.still_stale_after_1s_pct:8.1f}% "
                      f"{s.after_2s_pct:5.1f}% {s.after_5s_pct:5.1f}% {s.stale_rs_per_lot:13.1f}")
        print()
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "reprice_speed.csv"), index=False)
    print("reaction = seconds until the option's mid first changes after the index jump (0 = same second).")
    print("Rs/lot behind = how far the untouched quote is from where the index move says it should be.")
    print("Saved", os.path.join(REPORTS, "reprice_speed.csv"))


if __name__ == "__main__":
    main()
