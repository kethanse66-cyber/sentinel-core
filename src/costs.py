"""SENTINEL Oct 11 - NSE cost model and net economics of every simulated fill.

Charges for NSE index options, as published on Zerodha's charges page (checked 2026-10-11):
  STT            0.15% of premium, SELL side only   (raised from 0.10% by Budget 2026, effective 2026-04-01)
  NSE txn charge 0.03553% of premium, both sides
  Stamp duty     0.003% of premium, BUY side only
  SEBI fee       Rs 10 per crore of premium
  IPFT           Rs 0.01 per crore (+GST) - negligible, included
  GST            18% on (brokerage + exchange txn + SEBI)
  Brokerage      two schemes: 'member' = 0 (exchange member / prop desk), 'retail' = Rs 20 per executed order

Input : queue-model fills (proportional cancellation scenario only - queue_model.py saves no other scenario),
        C:\\quant-data\\sentinel\\replay\\queue\\fills_<inst>_<date>.parquet, plus reports\\queue_summary.csv for day counts.
        Every average uses the SAME fills: those with a valid 60 s markout.
Output: E:\\sentinel\\reports\\costs_summary.csv, markout_curves_<inst>.png (hero figure 1 v0)

Per fill (Rs per lot, + = good for us):
  spread capture (at the fill)  +  adverse markout (mid move after h seconds)  -  costs  =  net at horizon h
Not modelled: exchange liquidity-provider rebates or incentive schemes (would lower costs for a registered MM).
"""
import glob, json, os
import numpy as np
import pandas as pd

BASE = r"C:\quant-data\sentinel"
REPORTS = r"E:\sentinel\reports"
CONFIG = r"E:\sentinel\config\nse_costs.json"
FILLS = os.path.join(BASE, "replay", "queue", "fills_*.parquet")
LOT = {"nifty": 65, "banknifty": 30}
HORIZONS = [1, 5, 30, 60]

RATES = {
    "source": "https://zerodha.com/charges/ (NSE F&O options), checked 2026-10-11; STT per Budget 2026, effective 2026-04-01",
    "stt_sell": 0.0015,
    "exchange_txn": 0.0003553,
    "stamp_buy": 0.00003,
    "sebi_per_crore": 10.0,
    "ipft_per_crore": 0.01,
    "gst": 0.18,
    "brokerage_per_order": {"member": 0.0, "retail": 20.0},
}


def fill_costs(price, side, lot, scheme, r=RATES):
    """Cost in Rs of one fill of one lot. side: +1 = we bought, -1 = we sold. Vectorised."""
    price = np.asarray(price, float)
    side = np.asarray(side)
    value = price * lot
    crore = 1e7
    stt = np.where(side < 0, r["stt_sell"] * value, 0.0)
    exch = r["exchange_txn"] * value
    stamp = np.where(side > 0, r["stamp_buy"] * value, 0.0)
    sebi = r["sebi_per_crore"] * value / crore
    ipft = r["ipft_per_crore"] * value / crore
    brok = np.full(value.shape, r["brokerage_per_order"][scheme])
    gst = r["gst"] * (brok + exch + sebi + ipft)
    return {"stt": stt, "exchange": exch, "stamp": stamp, "sebi": sebi + ipft, "brokerage": brok, "gst": gst,
            "total": stt + exch + stamp + sebi + ipft + brok + gst}


def self_test():
    c = fill_costs([150.0], [-1], 65, "member")
    exp = {"stt": 14.625, "exchange": 3.464175, "stamp": 0.0}
    ok = all(abs(c[k][0] - v) < 1e-6 for k, v in exp.items())
    c2 = fill_costs([150.0], [1], 65, "retail")
    ok &= abs(c2["stamp"][0] - 0.2925) < 1e-9 and c2["stt"][0] == 0 and abs(c2["brokerage"][0] - 20) < 1e-9
    print(f"[{'PASS' if ok else 'FAIL'}] cost self-test: sell 1 NIFTY lot @150 member -> STT {c['stt'][0]:.2f}, "
          f"exch {c['exchange'][0]:.2f}, total {c['total'][0]:.2f}; buy retail -> total {c2['total'][0]:.2f}")
    return ok


def main():
    os.makedirs(os.path.dirname(CONFIG), exist_ok=True)
    with open(CONFIG, "w") as f:
        json.dump(RATES, f, indent=2)
    if not self_test():
        return
    files = sorted(glob.glob(FILLS))
    if not files:
        print("no queue-model fills found - run queue_model.py first")
        return
    # trading days per instrument = every replayed day (also days with zero fills), from the queue summary
    qs = pd.read_csv(os.path.join(REPORTS, "queue_summary.csv"))
    ndays = qs.groupby("inst")["days"].max().to_dict()
    acc = {}
    for fp in files:
        d = pd.read_parquet(fp)
        if "scenario" in d.columns:                  # queue_model saves proportional only; guard anyway
            d = d[d["scenario"] == "proportional"]
        if d.empty:
            continue
        inst = d["inst"].iloc[0]
        lot = LOT[inst]
        # one sample for everything: fills whose 60 s markout exists (drops fills in the last minute of the day)
        d = d[d["mo_60s"].notna()]
        for strat, g in d.groupby("strategy"):
            a = acc.setdefault((inst, strat), {"n": 0, "spread": 0.0, "stt": 0.0, "exchange": 0.0, "stamp": 0.0,
                                               "gst_member": 0.0, "brok_retail": 0.0, "gst_retail": 0.0,
                                               "cost_member": 0.0, "cost_retail": 0.0, "premium": 0.0,
                                               **{f"adv{h}": 0.0 for h in HORIZONS},
                                               **{f"n{h}": 0 for h in HORIZONS}})
            cm = fill_costs(g["price"].values, g["side"].values, lot, "member")
            cr = fill_costs(g["price"].values, g["side"].values, lot, "retail")
            a["n"] += len(g)
            a["spread"] += g["spread_capture"].sum()
            a["premium"] += (g["price"] * lot).sum()
            for k in ("stt", "exchange", "stamp"):
                a[k] += cm[k].sum()
            a["gst_member"] += cm["gst"].sum()
            a["brok_retail"] += cr["brokerage"].sum()
            a["gst_retail"] += cr["gst"].sum()
            a["cost_member"] += cm["total"].sum()
            a["cost_retail"] += cr["total"].sum()
            for h in HORIZONS:
                v = g[f"mo_{h}s"]
                a[f"adv{h}"] += v.sum()
                a[f"n{h}"] += int(v.notna().sum())
    rows = []
    for (inst, strat), a in acc.items():
        n, nd = a["n"], ndays[inst]
        r = {"inst": inst, "strategy": strat, "days": nd, "fills_per_day": n / nd,
             "avg_premium_per_lot_rs": a["premium"] / n, "spread_rs": a["spread"] / n}
        for h in HORIZONS:
            r[f"adv_{h}s_rs"] = a[f"adv{h}"] / max(a[f"n{h}"], 1)
        r.update({"stt_rs": a["stt"] / n, "exchange_rs": a["exchange"] / n, "stamp_rs": a["stamp"] / n,
                  "cost_member_rs": a["cost_member"] / n, "cost_retail_rs": a["cost_retail"] / n})
        r["net_60s_member_rs"] = r["spread_rs"] + r["adv_60s_rs"] - r["cost_member_rs"]
        r["net_60s_retail_rs"] = r["spread_rs"] + r["adv_60s_rs"] - r["cost_retail_rs"]
        r["net_per_day_member_rs"] = r["net_60s_member_rs"] * r["fills_per_day"]
        r["costs_cover_by_spread_pct"] = 100 * r["spread_rs"] / r["cost_member_rs"]
        rows.append(r)
    S = pd.DataFrame(rows).sort_values(["inst", "strategy"])
    os.makedirs(REPORTS, exist_ok=True)
    S.to_csv(os.path.join(REPORTS, "costs_summary.csv"), index=False)

    print("\nNET ECONOMICS PER FILL - Rs per lot, queue model (proportional), 60 s horizon")
    print(f"{'inst':9s} {'strat':5s} {'fills/day':>9s} {'premium':>8s} {'spread':>7s} {'adv60s':>7s} "
          f"{'STT':>6s} {'exch':>6s} {'cost(member)':>12s} {'cost(retail)':>12s} {'NET member':>10s} {'NET retail':>10s} "
          f"{'NET/day member':>14s}")
    for _, r in S.iterrows():
        print(f"{r.inst:9s} {r.strategy:5s} {r.fills_per_day:9.0f} {r.avg_premium_per_lot_rs:8.0f} {r.spread_rs:7.2f} "
              f"{r.adv_60s_rs:7.2f} {r.stt_rs:6.2f} {r.exchange_rs:6.2f} {r.cost_member_rs:12.2f} {r.cost_retail_rs:12.2f} "
              f"{r.net_60s_member_rs:10.2f} {r.net_60s_retail_rs:10.2f} {r.net_per_day_member_rs:14.0f}")
    print("\nmember = no brokerage (exchange member / prop desk); retail = Rs 20 per order. Rates saved to", CONFIG)
    print("Saved", os.path.join(REPORTS, "costs_summary.csv"))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping figure")
        return
    for inst in S["inst"].unique():
        fig, ax = plt.subplots(figsize=(8, 4.8))
        sub = S[S["inst"] == inst]
        xs = [0] + HORIZONS
        for _, r in sub.iterrows():
            ys = [r.spread_rs] + [r.spread_rs + r[f"adv_{h}s_rs"] for h in HORIZONS]
            ax.plot(range(len(xs)), ys, marker="o", lw=1.6, label=r.strategy)
        cost = sub["cost_member_rs"].mean()
        ax.axhline(0, color="#888", lw=0.8)
        ax.axhline(cost, color="#b03030", ls="--", lw=1.2, label=f"avg cost per fill (member) Rs {cost:.1f}")
        ax.set_xticks(range(len(xs)))
        ax.set_xticklabels(["at fill"] + [f"+{h}s" for h in HORIZONS])
        ax.set_ylabel("Rs per lot per fill (spread + mid move after fill)")
        ax.set_title(f"{inst.upper()}: markout curves by strategy (queue model, before costs)", fontsize=10.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        path = os.path.join(REPORTS, f"markout_curves_{inst}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print("Saved", path)


if __name__ == "__main__":
    main()
