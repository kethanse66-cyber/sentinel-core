"""SENTINEL Oct 12 - toxicity features: early-warning signals that a fill is about to be a bad one.

Every second of the replay grid (09:20:00-15:25:00), for every option, using only information known at
the END of that second (no look-ahead). Tomorrow (Oct 13) each feature is tested against the markouts of
the fills that happened in the NEXT second.

  1. Underlying moved first (the "stale quote" signal)
       spot_ret_ks  = log return of the index over the last k seconds, in basis points      (k = 1, 2, 5)
       lag_ks       = delta * (S_t - S_{t-k})  -  (mid_t - mid_{t-k})                    Rs per unit
                      = how far the option's quote is BEHIND where the index move says it should be.
                      lag > 0: option should be higher -> our ASK is stale (cheap).
                      lag < 0: option should be lower  -> our BID is stale (too high).
       stale_lag    = delta * (index move since this option's mid last changed)           Rs per unit
                      the cleanest version: resets to 0 the moment the quote catches up.
       stale_secs   = seconds since this option's mid last changed
       book_age     = seconds since the option's last valid quote update. When it is above MAX_QUOTE_AGE_S (10 s,
                      the replay's own no-quote rule) all option features are NaN: a dead book is never quoted.
       delta from Black-76 on the latest 1-minute IV snapshot (build_iv.py output), converted from forward to
       spot sensitivity (x F/S). A snapshot stamped m uses quotes at or before m (build_iv merge is backward).
  2. Order-flow imbalance on the option itself (Cont-Kukanov-Stoikov, best level, event by event)
       ofi_ks       = OFI summed over the last k seconds (k = 1, 5), in option UNITS (Kite's displayed
                      quantity; divide by the lot size for lots). All quote updates inside a second are summed.
       ofi_5s_z     = ofi_5s / its rolling std over the last 5 minutes (scale-free, like ofi_norm in the paper)
  3. IV shock
       iv_chg_5m    = change in this option's mid IV vs the snapshot 5 minutes earlier (by time), in vol points
  4. Open-interest change (only if the raw data has an 'oi' column)
       oi_chg_5m    = % change in open interest over the last 5 minutes
  5. Volatility regime (simple stand-in until the HMM stressed probability is added)
       rv_ratio     = index realised vol over the last 60 s / the day's median of that so far (expanding, causal)
       spot_age     = seconds since the last index tick; above MAX_SPOT_AGE_S (5 s) every index-based feature
                      (spot_ret, lag, stale_lag, rv_ratio) is NaN, so a frozen index cannot fake a signal.
  Units: spot_ret in basis points; lag/stale_lag in Rs per option unit (x lot size for Rs per lot);
         ofi in option units; iv_chg in volatility points; oi_chg in %; ages in seconds.

Output: C:\\quant-data\\sentinel\\toxicity\\<inst>\\date=<day>\\features.parquet   (one row per option per second)
        column t = second index on the replay grid, identical to replay.py / queue_model.py fill times.
"""
import glob, os, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm
from replay import BASE, INST, EXCLUDE, MAX_QUOTE_AGE_S, to_ist

OUT = os.path.join(BASE, "toxicity")
SPOT_TOKEN = {"nifty": 256265, "banknifty": 260105}
K_SPOT = (1, 2, 5)
K_OFI = (1, 5)
Z_WIN = 300                    # seconds, rolling std window for ofi_5s_z
RV_WIN = 60                    # seconds, realised-vol window
MAX_SPOT_AGE_S = 5             # index tick older than this -> index-based features unknown
IV_LAG_MIN = 5


def grid_for(ds):
    day = pd.Timestamp(ds)
    return pd.date_range(day + pd.Timedelta("09:20:00"), day + pd.Timedelta("15:25:00"), freq="s").astype("datetime64[ns]")


def per_second_last(ts, values, grid):
    """Last value inside each second, carried forward onto the grid."""
    s = pd.Series(values, index=ts.dt.floor("s")).groupby(level=0).last()
    return s.reindex(grid.union(s.index)).ffill().reindex(grid).values


def ofi_events(g):
    """Best-level OFI per quote update (CKS 2014): buying pressure minus selling pressure."""
    bp, bq = g["bid_price_1"].values, g["bid_qty_1"].values.astype(float)
    ap, aq = g["ask_price_1"].values, g["ask_qty_1"].values.astype(float)
    pbp, pbq, pap, paq = np.roll(bp, 1), np.roll(bq, 1), np.roll(ap, 1), np.roll(aq, 1)
    d_bid = np.where(bp > pbp, bq, np.where(bp == pbp, bq - pbq, -pbq))     # up: +new line | same: new-old | down: -old line
    d_ask = np.where(ap < pap, aq, np.where(ap == pap, aq - paq, -paq))     # down = sellers more eager: +new line
    ofi = d_bid - d_ask
    ofi[0] = 0.0
    bad = ~((bp > 0) & (ap > bp) & (pbp > 0) & (pap > pbp))
    ofi[bad] = 0.0
    return ofi


def deltas(iv_day, tokens):
    """Per (minute, token) Black-76 delta wrt the forward and mid IV; IV gaps filled from the same strike's other leg."""
    v = iv_day[iv_day["instrument_token"].isin(tokens)].copy()
    v["iv"] = v["iv_mid"].fillna(v.groupby(["ts", "strike", "expiry_dt"])["iv_mid"].transform("mean"))
    v["ts"] = pd.to_datetime(v["ts"]).astype("datetime64[ns]")
    v = v.sort_values(["instrument_token", "ts"])
    v["iv"] = v.groupby("instrument_token")["iv"].ffill()
    sig, T = v["iv"].values, np.maximum(v["T"].values, 1e-6)
    d1 = (np.log(v["F"].values / v["strike"].values) + 0.5 * sig ** 2 * T) / (sig * np.sqrt(T))
    call = v["opt_type"].values == "CE"
    # Black-76 delta is per unit move of the FORWARD; dF/dS = F/S, so the spot delta is delta_F * F/S
    v["delta"] = v["D"].values * np.where(call, norm.cdf(d1), norm.cdf(d1) - 1.0) * (v["F"].values / v["S"].values)
    # IV change against the snapshot 5 minutes earlier BY TIME (tolerance 30 s), not 5 rows earlier
    prev = v[["ts", "instrument_token", "iv"]].rename(columns={"iv": "iv_prev"}).copy()
    prev["ts"] = prev["ts"] + pd.Timedelta(minutes=IV_LAG_MIN)
    v = pd.merge_asof(v.sort_values("ts"), prev.sort_values("ts"), on="ts", by="instrument_token",
                      direction="backward", tolerance=pd.Timedelta(seconds=30))
    v["iv_chg"] = (v["iv"] - v["iv_prev"]) * 100   # vol points
    return v[["ts", "instrument_token", "delta", "iv_chg"]]


def day_features(inst, d, ds, tm):
    grid = grid_for(ds)
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    tokens = set(opts["instrument_token"])
    spot_tok = SPOT_TOKEN[inst]
    names = set(pq.read_schema(glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True)[0]).names)
    has_oi = "oi" in names
    cols = ["instrument_token", "recv", "last_price", "bid_price_1", "ask_price_1", "bid_qty_1", "ask_qty_1"] + (["oi"] if has_oi else [])
    df = pd.read_parquet(d, columns=cols)
    df = df[df["instrument_token"].isin(tokens | {spot_tok})]
    df["recv"] = to_ist(df["recv"])
    df = df.sort_values(["instrument_token", "recv"], kind="stable")

    sp = df[df["instrument_token"] == spot_tok]
    if sp.empty:
        return None, has_oi
    S = per_second_last(sp["recv"], sp["last_price"].where(sp["last_price"] > 0).values, grid)
    # index freshness: seconds since the last index tick. Older than MAX_SPOT_AGE_S -> every index-based
    # feature is unknown (an old index price would fake a stale-quote signal)
    tick_sec = set(sp.loc[sp["last_price"] > 0, "recv"].dt.floor("s"))
    has_tick = np.array([g in tick_sec for g in grid])
    last_tick = pd.Series(np.where(has_tick, np.arange(len(grid)), np.nan)).ffill().values
    spot_age = np.where(np.isnan(last_tick), np.inf, np.arange(len(grid)) - last_tick)
    S = np.where(spot_age > MAX_SPOT_AGE_S, np.nan, S)
    lnS = np.log(S)
    spot_ret = {k: (lnS - np.roll(lnS, k)) * 1e4 for k in K_SPOT}
    for k in K_SPOT:
        spot_ret[k][:k] = np.nan
    r1 = np.diff(lnS, prepend=np.nan)
    rv = pd.Series(r1).rolling(RV_WIN, min_periods=RV_WIN // 2).std()
    rv_ratio = (rv / rv.expanding(min_periods=RV_WIN).median()).values

    iv_path = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
    dv = deltas(pd.read_parquet(iv_path), tokens) if os.path.exists(iv_path) else None

    frames = []
    n = len(grid)
    tvec = np.arange(n, dtype=np.int32)
    for tok, g in df[df["instrument_token"] != spot_tok].groupby("instrument_token", sort=False):
        ok = (g["bid_price_1"] > 0) & (g["ask_price_1"] > g["bid_price_1"])
        mid_ev = ((g["bid_price_1"] + g["ask_price_1"]) / 2).where(ok)
        mid = per_second_last(g["recv"], mid_ev.values, grid)
        ofi_sec = pd.Series(ofi_events(g), index=g["recv"].dt.floor("s").values).groupby(level=0).sum()
        ofi1 = ofi_sec.reindex(grid, fill_value=0.0).values
        f = {"token": np.full(n, tok, dtype=np.int64), "t": tvec}
        for k in K_SPOT:
            f[f"spot_ret_{k}s"] = spot_ret[k]
        if dv is not None:
            dt = dv[dv["instrument_token"] == tok]
            if len(dt):
                # the minute snapshot stamped m uses quotes up to m, so it is known from second m on
                m = pd.merge_asof(pd.DataFrame({"ts": grid}), dt[["ts", "delta", "iv_chg"]].sort_values("ts"),
                                  on="ts", direction="backward")
                delta, ivc = m["delta"].values, m["iv_chg"].values
            else:
                delta = ivc = np.full(n, np.nan)
        else:
            delta = ivc = np.full(n, np.nan)
        for k in K_SPOT:
            dS = S - np.roll(S, k)
            dm = mid - np.roll(mid, k)
            lag = delta * dS - dm
            lag[:k] = np.nan
            f[f"lag_{k}s"] = lag
        # stale_lag: index move since this option's mid last changed, times delta (Rs per unit). A quote that
        # caught up resets to 0, so a catch-up is not mistaken for a new warning (lag_1s would flip sign there).
        changed = np.r_[True, np.abs(np.diff(mid)) > 1e-9] & ~np.isnan(mid)
        anchor = pd.Series(np.where(changed, np.arange(n), np.nan)).ffill().values
        okA = ~np.isnan(anchor)
        S_anchor = np.full(n, np.nan)
        S_anchor[okA] = S[anchor[okA].astype(int)]
        f["stale_lag"] = delta * (S - S_anchor)
        f["stale_secs"] = np.where(okA, np.arange(n) - anchor, np.nan)
        # book age: seconds since the last VALID quote update. Same rule as replay.py (MAX_QUOTE_AGE_S): a dead
        # book is never quoted, so its features are unknown (NaN), not huge carried-forward numbers.
        valid_sec = pd.Series(1.0, index=g["recv"].dt.floor("s")[ok.values].values).groupby(level=0).size()
        has_upd = valid_sec.reindex(grid, fill_value=0).values > 0
        last_upd = pd.Series(np.where(has_upd, np.arange(n), np.nan)).ffill().values
        book_age = np.where(np.isnan(last_upd), np.inf, np.arange(n) - last_upd)
        f["book_age"] = book_age
        dead = book_age > MAX_QUOTE_AGE_S
        o = pd.Series(ofi1)
        for k in K_OFI:
            f[f"ofi_{k}s"] = o.rolling(k, min_periods=1).sum().values
        sd = pd.Series(f["ofi_5s"]).rolling(Z_WIN, min_periods=60).std().replace(0, np.nan)
        f["ofi_5s_z"] = (f["ofi_5s"] / sd).values
        f["delta"] = delta
        f["iv_chg_5m"] = ivc
        if has_oi:
            oi = per_second_last(g["recv"], g["oi"].where(g["oi"] > 0).values, grid)
            prev = np.roll(oi, 300)
            prev[:300] = np.nan
            f["oi_chg_5m"] = (oi / prev - 1) * 100
        f["rv_ratio"] = rv_ratio
        f["spot_age"] = np.where(np.isinf(spot_age), np.nan, spot_age)
        for c in [c for c in f if c.startswith(("lag_", "stale_", "ofi_", "iv_chg", "oi_chg")) or c == "delta"]:
            f[c] = np.where(dead, np.nan, f[c])
        f["book_age"] = np.where(np.isinf(book_age), np.nan, book_age)
        F = pd.DataFrame(f)
        num = [c for c in F.columns if c not in ("token", "t")]
        F[num] = F[num].astype("float32")
        frames.append(F)
    return (pd.concat(frames, ignore_index=True) if frames else None), has_oi


def ofi_self_test():
    """Hand-worked cases (the Oct 11 rules). Each row: previous quote -> new quote -> expected OFI."""
    cases = [  # (bid_px, bid_qty, ask_px, ask_qty) before, after, expected
        ((100.00, 500, 100.10, 400), (100.05, 300, 100.10, 400), +300),   # bid up: + new line
        ((100.00, 500, 100.10, 400), (99.95, 700, 100.10, 400), -500),    # bid down: - old line
        ((100.00, 400, 100.10, 400), (100.00, 1000, 100.10, 400), +600),  # bid same: new - old
        ((100.00, 500, 100.10, 400), (100.00, 500, 100.05, 700), -700),   # ask down (sellers eager): - (+700)
        ((100.00, 500, 100.05, 500), (100.00, 500, 100.10, 200), +500),   # ask up (eager sellers gone): - (-500)
        ((100.00, 500, 100.10, 400), (100.00, 500, 100.10, 900), -500),   # ask same, line grew: - (+500)
        ((100.00, 600, 100.10, 400), (100.00, 600, 100.10, 900), -500),   # same, only ask changed
        ((100.00, 500, 100.10, 400), (0.0, 0, 100.10, 400), 0),           # invalid new quote: ignored
        ((0.0, 0, 100.10, 400), (100.00, 500, 100.10, 400), 0),           # invalid previous quote: ignored
        ((100.00, 500, 100.10, 400), (100.10, 300, 100.10, 400), 0),      # crossed/locked new book: ignored
        ((100.00, 500, 100.10, 400), (100.05, 200, 100.15, 300), +600),   # both move up: +200 - (-400)
        ((100.00, 500, 100.10, 400), (99.95, 600, 100.05, 100), -600),    # both move down: -500 - (+100)
    ]
    ok = True
    for before, after, exp in cases:
        g = pd.DataFrame([before, after], columns=["bid_price_1", "bid_qty_1", "ask_price_1", "ask_qty_1"])
        got = ofi_events(g)[1]
        if abs(got - exp) > 1e-9:
            ok = False
            print(f"  OFI test FAILED: {before} -> {after}: expected {exp}, got {got}")
    print(f"[{'PASS' if ok else 'FAIL'}] OFI self-test: {len(cases)} hand-worked cases "
          "(+ = buying pressure, - = selling pressure)")
    return ok


def main():
    if not ofi_self_test():
        return
    t0 = time.time()
    summary = []
    for inst, sub in INST.items():
        root = os.path.join(BASE, sub)
        tm_path = os.path.join(root, "token_map.parquet")
        if not os.path.exists(tm_path):
            continue
        tm = pd.read_parquet(tm_path)
        tm["date"] = tm["date"].astype(str).str[:10]
        print(f"\n===== {inst.upper()} =====")
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) in EXCLUDE or not glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
                continue
            out_dir = os.path.join(OUT, inst, f"date={ds}")
            out = os.path.join(out_dir, "features.parquet")
            if os.path.exists(out):
                F = pd.read_parquet(out)
                has_oi = "oi_chg_5m" in F.columns
            else:
                F, has_oi = day_features(inst, d, ds, tm)
                if F is None:
                    print(f"{ds}  no index or option data - skipped")
                    continue
                os.makedirs(out_dir, exist_ok=True)
                F.to_parquet(out, index=False)
            jump = (F.drop_duplicates("t")["spot_ret_1s"].abs() > 2).mean() * 100
            lag_cov = F["stale_lag"].notna().mean() * 100
            alag = F["stale_lag"].abs()
            summary.append({"inst": inst, "date": ds, "options": F["token"].nunique(), "rows": len(F),
                            "spot_jump_secs_pct": jump, "lag_coverage_pct": lag_cov,
                            "stale_lag_p50": alag.median(), "stale_lag_p99": alag.quantile(0.99),
                            "ofi5_z_p99": F["ofi_5s_z"].abs().quantile(0.99), "has_oi": has_oi})
            s = summary[-1]
            print(f"{ds}  options {s['options']:3d}  seconds with |index move| > 2 bp: {jump:4.1f}%  "
                  f"usable (live book + delta) {lag_cov:5.1f}%  |stale lag| median Rs {s['stale_lag_p50']:.2f}, 99th pct Rs {s['stale_lag_p99']:.2f}  "
                  f"OI {'yes' if has_oi else 'no'}  ({time.time() - t0:4.0f}s)")
    if summary:
        from replay import REPORTS
        os.makedirs(REPORTS, exist_ok=True)
        pd.DataFrame(summary).to_csv(os.path.join(REPORTS, "toxicity_features_summary.csv"), index=False)
        print("\nSaved features to", OUT, "and summary to", os.path.join(REPORTS, "toxicity_features_summary.csv"))
        print("Tomorrow (Oct 13): does each feature predict the markout of the NEXT second's fills?")


if __name__ == "__main__":
    main()
