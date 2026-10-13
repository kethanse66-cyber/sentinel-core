"""SENTINEL Oct 13 (extra) - flip sides: can WE be the fast trader who takes stale option quotes?

As a market maker we lose ~Rs 22 per fill to traders who hit our stale quotes. Test the other side:
  signal (end of second t) : the option's quote has not caught up with the index yet
                             |stale_lag| x lot >= Rs 20  (stale_lag = delta x index move since the option's mid
                             last changed; > 0 = option too cheap -> BUY, < 0 = too expensive -> SELL)
  entry (second t + L)     : cross the spread at the REAL best price of that second - buy at the ask, sell at the bid.
                             L = 1 or 2 s = our real reaction time (feed ~0.25 s + decide + send).
  exit  (H seconds later)  : cross the spread again (sell at the bid / buy at the ask), H = 5, 30, 60, 300 s
  one trade per option per COOLDOWN_S seconds, 1 lot, entries 09:20-15:10, development days only.
Scored per trade, Rs per lot:
  fair_move   = (mid at exit - mid at entry) x direction x lot      the edge before paying any spread
  net_member  = (exit price - entry price) x direction x lot - NSE costs, member (no brokerage)
  net_retail  = same with retail brokerage (Rs 20 per order + GST)   <- what you would actually pay
Not modelled: size available at the best price (1 lot is small), queue/price changes inside the second.
Output: E:\\sentinel\\reports\\stale_taker.csv (summary), stale_taker_trades.parquet (every trade)
"""
import glob, os, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, MAX_QUOTE_AGE_S, day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR

DEV_LAST_DAY = "2026-10-15"
MIN_STALE_RS = 20
LATENCIES = (1, 2)
HOLDS = (5, 30, 60, 300)
COOLDOWN_S = 60
LAST_ENTRY = "15:10:00"
X_BUCKETS = ([20, 50, 100, np.inf], ["Rs 20-50", "Rs 50-100", "Rs 100+"])
MNY = ([0, 0.15, 0.35, 0.65, 1.01], ["far OTM", "OTM", "ATM", "ITM"])


def book_ok(mid, bb, ba, age, i):
    """A tradable book at index i: finite, positive bid, ask above bid, quote not older than MAX_QUOTE_AGE_S."""
    return (np.isfinite(mid[i]) & np.isfinite(bb[i]) & np.isfinite(ba[i]) & (bb[i] > 0) & (ba[i] > bb[i])
            & (age[i] <= MAX_QUOTE_AGE_S))


def pick_signals(t, cooldown):
    """Keep the first signal, then the next one at least `cooldown` seconds later (t sorted)."""
    keep, last = [], -10 ** 9
    for x in t:
        if x - last >= cooldown:
            keep.append(x)
            last = x
    return np.array(keep, dtype=np.int64)


def main():
    t0 = time.time()
    trades = []
    eligible = {}                                                        # inst -> every development day tested
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm_path = os.path.join(root, "token_map.parquet")
        if not os.path.exists(tm_path):
            continue
        tm = pd.read_parquet(tm_path)
        tm["date"] = tm["date"].astype(str).str[:10]
        lot = LOT[inst]
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE or not os.path.exists(feat):
                continue
            F_all = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "delta"])
            eligible.setdefault(inst, []).append(ds)                     # counts even if it has no trades
            lag_at = F_all.set_index(["token", "t"])["stale_lag"]
            F = F_all[(F_all["stale_lag"].abs() * lot >= MIN_STALE_RS) & F_all["delta"].notna()]
            if F.empty:
                continue
            grid, per = day_arrays(d, set(F["token"].unique()), ds)
            n = len(grid)
            last_entry = int((pd.Timestamp(f"{ds} {LAST_ENTRY}") - grid[0]).total_seconds())
            for tok, g in F.groupby("token"):
                if tok not in per:
                    continue
                p = per[tok]
                mid, bb, ba, age = p["mid"].values, p["bb"].values, p["ba"].values, p["age"].values
                g = g.sort_values("t")
                ts = pick_signals(g["t"].values, COOLDOWN_S)
                ts = ts[(ts >= 0) & (ts <= last_entry) & (ts < n)]              # grid starts at 09:20 -> t >= 0
                if not len(ts):
                    continue
                sig = g.set_index("t").loc[ts]
                direction = np.sign(sig["stale_lag"].values)            # +1 buy, -1 sell
                for L in LATENCIES:
                    te = ts + L
                    ok_e = (te < n)
                    te_c = np.minimum(te, n - 1)
                    ok_e &= book_ok(mid, bb, ba, age, te_c)
                    # mispricing still left when our order arrives (Rs per lot, + = still in our favour)
                    left = lag_at.reindex(list(zip(np.full(len(te_c), tok), te_c))).values * direction * lot
                    entry_px = np.where(direction > 0, ba[te_c], bb[te_c])
                    moved = mid[te_c] != mid[np.minimum(ts, n - 1)]      # quote already changed before we arrive
                    for H in HOLDS:
                        tx = te + H
                        tx_c = np.minimum(tx, n - 1)
                        ok = ok_e & (tx < n) & book_ok(mid, bb, ba, age, tx_c)
                        if not ok.any():
                            continue
                        exit_px = np.where(direction > 0, bb[tx_c], ba[tx_c])
                        dr, ep, xp = direction[ok], entry_px[ok], exit_px[ok]
                        fair = (mid[tx_c][ok] - mid[te_c][ok]) * dr * lot
                        gross = (xp - ep) * dr * lot
                        cm = fill_costs(ep, dr, lot, "member")["total"] + fill_costs(xp, -dr, lot, "member")["total"]
                        cr = fill_costs(ep, dr, lot, "retail")["total"] + fill_costs(xp, -dr, lot, "retail")["total"]
                        trades.append(pd.DataFrame({
                            "inst": inst, "date": ds, "token": tok, "t": ts[ok], "latency_s": L, "hold_s": H,
                            "direction": dr, "stale_rs": np.abs(sig["stale_lag"].values[ok]) * lot,
                            "abs_delta": np.abs(sig["delta"].values[ok]), "entry_px": ep, "exit_px": xp,
                            "moved_before_entry": moved[ok], "left_at_entry_rs": left[ok],
                            "entry_spread_rs": (ba[te_c] - bb[te_c])[ok] * lot, "exit_spread_rs": (ba[tx_c] - bb[tx_c])[ok] * lot,
                            "fair_move": fair,
                            "spread_paid": fair - gross, "net_member": gross - cm, "net_retail": gross - cr}))
            print(f"{inst:9s} {ds} ({time.time() - t0:4.0f}s)")
    if not trades:
        print("no trades - check the features files")
        return
    T = pd.concat(trades, ignore_index=True)
    T["size_bucket"] = pd.cut(T["stale_rs"], X_BUCKETS[0], labels=X_BUCKETS[1], right=False).astype(str)
    T["mny"] = pd.cut(T["abs_delta"], MNY[0], labels=MNY[1]).astype(str)
    os.makedirs(REPORTS, exist_ok=True)
    T.to_parquet(os.path.join(REPORTS, "stale_taker_trades.parquet"), index=False)

    rows = []

    def line(inst, label, g, nd, alldays):
        day = g.groupby("date")["net_retail"].sum().reindex(alldays, fill_value=0)
        r = {"inst": inst, "group": label, "trades_per_day": len(g) / nd, "fair_move": g["fair_move"].mean(),
             "spread_paid": g["spread_paid"].mean(), "net_member": g["net_member"].mean(),
             "net_retail": g["net_retail"].mean(), "net_retail_per_day": day.mean(),
             "plus_days": int((day > 0).sum()), "days": nd, "moved_before_entry_pct": g["moved_before_entry"].mean() * 100,
             "stale_at_signal_rs": g["stale_rs"].mean(), "left_at_entry_rs": g["left_at_entry_rs"].mean()}
        rows.append(r)
        print(f"{label:34s} {r['trades_per_day']:8.0f} {r['stale_at_signal_rs']:7.0f} {r['left_at_entry_rs']:+7.0f} {r['fair_move']:+8.1f} {r['spread_paid']:8.1f} {r['net_member']:+8.1f} "
              f"{r['net_retail']:+8.1f} {r['net_retail_per_day']:+10.0f} {r['plus_days']:3d}/{nd} {r['moved_before_entry_pct']:6.0f}%")

    hdr = (f"{'':34s} {'trades/d':>8s} {'signal':>7s} {'left':>7s} {'fair':>8s} {'spread':>8s} {'net mem':>8s} {'net ret':>8s} {'ret/day':>10s} "
           f"{'+days':>6s} {'moved':>7s}")
    for inst, gi in T.groupby("inst"):
        alldays = sorted(eligible[inst]); nd = len(alldays)                # ALL tested days, incl. days with no trade
        print(f"\n===== {inst.upper()}: {nd} development days, Rs per lot per trade =====")
        print("trades/d = per day for THIS delay/hold setting | signal = Rs behind at the signal | left = Rs still behind "
              "when we arrive")
        print("fair = edge before spread | spread = paid crossing in and out | net mem / net ret = after all costs "
              "(member / retail) | moved = quote already changed when we arrive")
        print(hdr)
        for (L, H), g in gi.groupby(["latency_s", "hold_s"]):
            line(inst, f"delay {L}s, hold {H:3d}s, all", g, nd, alldays)
        print()
        base = gi[(gi["latency_s"] == 1) & (gi["hold_s"] == 60)]
        for b in X_BUCKETS[1]:
            line(inst, f"delay 1s, hold 60s, stale {b}", base[base["size_bucket"] == b], nd, alldays)
        for m in MNY[1]:
            line(inst, f"delay 1s, hold 60s, {m}", base[base["mny"] == m], nd, alldays)
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "stale_taker.csv"), index=False)
    print("\nIf 'fair' is positive but 'net' negative: the edge is real but smaller than the spread + costs.")
    print("If 'fair' is about zero: the stale quotes are not really mispriced (or others take them before us).")
    print("Saved", os.path.join(REPORTS, "stale_taker.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
