"""SENTINEL Oct 12 (extra) - Test A: how late does our data arrive? (NSE exchange time -> our EC2 receive time)

Every logged tick has two clocks: exchange_timestamp (stamped by NSE / the broker) and recv (when our EC2
logger received it). delay = recv - exchange_timestamp.

If the exchange clock only has whole seconds (checked below), a tick stamped 10:00:05 happened somewhere in
10:00:05.000-10:00:05.999, so the observed delay = true delay + a random 0-1 s. Then:
    true delay ~ the LOW end of the observed delays (1st percentile), and the median overstates it by ~0.5 s.
The script prints which case applies. EC2 keeps its clock in sync (NTP), so clock skew is small next to this.

Output: E:\\sentinel\\reports\\feed_latency.csv (per instrument, day, index vs options)
"""
import glob, os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from replay import BASE, REPORTS, INST, EXCLUDE, to_ist
from toxicity_features import SPOT_TOKEN


def main():
    rows = []
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            files = glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True)
            if (inst, ds) in EXCLUDE or not files:
                continue
            if "exchange_timestamp" not in pq.read_schema(files[0]).names:
                print(f"{inst} {ds}: no exchange_timestamp column - skipped")
                continue
            df = pd.read_parquet(d, columns=["instrument_token", "exchange_timestamp", "recv"])
            ex = to_ist(df["exchange_timestamp"])
            rc = to_ist(df["recv"])
            delay = (rc - ex).dt.total_seconds()
            med = delay.median()
            for off in (19800.0, -19800.0):           # one clock in UTC, the other in IST (5 h 30 m)
                if abs(med - off) < 900:
                    delay = delay - off
            whole_sec = float((ex.dt.microsecond == 0).mean())
            hhmm = rc.dt.hour * 60 + rc.dt.minute
            ok = delay.notna() & (hhmm >= 9 * 60 + 15) & (hhmm <= 15 * 60 + 30) & (delay > -5) & (delay < 60)
            for kind, sel in (("index", df["instrument_token"] == SPOT_TOKEN[inst]),
                              ("options", df["instrument_token"] != SPOT_TOKEN[inst])):
                x = delay[ok & sel]
                if len(x) < 100:
                    continue
                rows.append({"inst": inst, "date": ds, "feed": kind, "ticks": len(x),
                             "exchange_clock_whole_seconds_pct": whole_sec * 100,
                             "p01_s": x.quantile(0.01), "median_s": x.median(), "p90_s": x.quantile(0.9),
                             "p99_s": x.quantile(0.99), "over_2s_pct": (x > 2).mean() * 100})
    if not rows:
        print("nothing measured")
        return
    R = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    R.to_csv(os.path.join(REPORTS, "feed_latency.csv"), index=False)
    whole = R["exchange_clock_whole_seconds_pct"].median()
    print(f"exchange clock: {whole:.0f}% of ticks stamped on a whole second "
          f"-> {'1-second resolution: true delay ~ the 1st-percentile column' if whole > 95 else 'sub-second resolution: the median is the delay'}\n")
    print(f"{'inst':9s} {'feed':8s} {'days':>4s} {'ticks/day':>10s} {'1st pct':>8s} {'median':>7s} {'90th':>7s} {'99th':>7s} {'>2s late':>8s}")
    for (inst, feed), g in R.groupby(["inst", "feed"]):
        print(f"{inst:9s} {feed:8s} {len(g):4d} {g['ticks'].mean():10,.0f} {g['p01_s'].median():7.2f}s {g['median_s'].median():6.2f}s "
              f"{g['p90_s'].median():6.2f}s {g['p99_s'].median():6.2f}s {g['over_2s_pct'].median():7.2f}%")
    worst = R.sort_values("p99_s", ascending=False).head(3)
    print("\nworst days (99th percentile delay):")
    for _, r in worst.iterrows():
        print(f"  {r.inst} {r.date} {r.feed}: 99th pct {r.p99_s:.2f}s, {r.over_2s_pct:.2f}% of ticks over 2 s late")
    print("\nSaved", os.path.join(REPORTS, "feed_latency.csv"))


if __name__ == "__main__":
    main()
