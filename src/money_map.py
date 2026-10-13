"""SENTINEL Oct 13 (extra) - where is the money? A ceiling check before building strategy D.

Question: if we simply did NOT trade in the two danger situations found today, would what is left make
money AFTER costs? If even this best case is negative, strategy D cannot work as planned - better to know now.

Danger rules (fixed before running this, from the Oct 13 validation - not tuned here):
  stale danger : our quote was >= Rs 20 per lot behind the index, and the index moved TOWARD our side
  stressed     : HMM p_stressed >= 0.5 (more likely stressed than calm)
For every queue-model fill (proportional scenario, every strategy), on development days only:
  net = spread capture + 60 s markout - NSE costs (member, no brokerage), Rs per lot
A fill with a missing feature is "unknown" (reported separately), never "safe".
DIAGNOSTIC, not a strategy and not a true upper bound: removing fills ignores how inventory, later quotes and
later fills would change. Read it as "is there any money in the safe fills at all?", not as tomorrow's P&L.
Output: E:\\sentinel\\reports\\money_map.csv
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, LOT, EXCLUDE
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR

FILLS = os.path.join(BASE, "replay", "queue")
DEV_LAST_DAY = "2026-10-15"
STALE_RS = 20
STRESS_P = 0.5
MNY = ([0, 0.15, 0.35, 0.65, 1.01], ["far OTM", "OTM", "ATM", "ITM"])


def main():
    t0 = time.time()
    parts = []
    for inst in LOT:
        for f in sorted(glob.glob(os.path.join(FILLS, f"fills_{inst}_*.parquet"))):
            ds = f.rsplit("_", 1)[-1].replace(".parquet", "")
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE or not os.path.exists(feat):
                continue
            fl = pd.read_parquet(f)                                        # queue_model.py writes ONLY the proportional scenario here
            fl = fl[fl["mo_60s"].notna()].copy()
            fl["tf"] = fl["t"] - 1                                         # what we knew when the quote was set
            F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed", "delta"]).rename(columns={"t": "tf"})
            m = fl.merge(F, on=["token", "tf"], how="left")
            side = m["side"].astype(float)
            m["net"] = m["spread_capture"] + m["mo_60s"] - fill_costs(m["price"].values, m["side"].values, LOT[inst], "member")["total"]
            m["gross"] = m["spread_capture"] + m["mo_60s"]
            # missing feature -> "unknown", never "safe"
            sd = (-side * m["stale_lag"] * LOT[inst]) >= STALE_RS
            st = m["p_stressed"] >= STRESS_P
            known = m["stale_lag"].notna() & m["p_stressed"].notna()
            m["stale_danger"] = sd & m["stale_lag"].notna()
            m["stressed"] = st & m["p_stressed"].notna()
            m["group"] = np.where(m["stale_danger"] | m["stressed"], "danger", np.where(known, "safe", "unknown"))
            m["mny"] = pd.cut(m["delta"].abs(), MNY[0], labels=MNY[1]).astype(str)
            a = (m.groupby(["strategy", "group", "stale_danger", "stressed", "mny"], observed=True)
                  .agg(n=("net", "size"), net=("net", "sum"), gross=("gross", "sum")).reset_index())
            a["inst"], a["date"] = inst, ds
            parts.append(a)
            print(f"{inst:9s} {ds} ({time.time() - t0:4.0f}s)")
    if not parts:
        print("no fills found")
        return
    A = pd.concat(parts, ignore_index=True)
    os.makedirs(REPORTS, exist_ok=True)
    A.to_csv(os.path.join(REPORTS, "money_map.csv"), index=False)

    known = lambda d: d["group"] != "unknown"
    rules = {"all fills (today)": lambda d: d.index == d.index,
             "skip stale danger": lambda d: known(d) & ~d["stale_danger"],
             "skip stressed": lambda d: known(d) & ~d["stressed"],
             "skip both = safe": lambda d: d["group"] == "safe",
             "(unknown, dropped)": lambda d: d["group"] == "unknown"}
    for inst, ai in A.groupby("inst"):
        nd = ai["date"].nunique()
        print(f"\n===== {inst.upper()}: {nd} development days. Rs per lot, AFTER costs (gross = before costs) =====")
        print(f"{'strategy':8s} {'rule':20s} {'fills/day':>9s} {'gross/fill':>10s} {'net/fill':>9s} {'net/day':>10s} {'+days':>6s}")
        for strat, g in ai.groupby("strategy"):
            for rname, rule in rules.items():
                h = g[rule(g)]
                day = h.groupby("date")["net"].sum().reindex(sorted(ai["date"].unique()), fill_value=0)
                n = h["n"].sum()
                print(f"{strat:8s} {rname:20s} {n / nd:9.0f} {h['gross'].sum() / max(n, 1):+10.2f} "
                      f"{h['net'].sum() / max(n, 1):+9.2f} {day.mean():+10.0f} {int((day > 0).sum()):3d}/{nd}")
            print()
        # where in the chain is the safe money? (skip both)
        safe = ai[ai["group"] == "safe"]
        T = safe.groupby(["strategy", "mny"]).agg(n=("n", "sum"), net=("net", "sum")).reset_index()
        T["net_per_fill"] = T["net"] / T["n"]
        P = T.pivot(index="strategy", columns="mny", values="net_per_fill").reindex(columns=MNY[1] + ["nan"]).dropna(axis=1, how="all")
        print(f"{inst.upper()} safe fills only (skip both): net Rs per lot per fill, by moneyness")
        print(P.round(2).to_string())
    print("\nDIAGNOSTIC only: skipping fills ignores inventory, later quotes and later fills - not a strategy result.")
    print("Units: spread capture, markout and costs are all Rs per lot per fill. +days = days with total net > 0 (not a significance test).")
    print("Saved", os.path.join(REPORTS, "money_map.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
