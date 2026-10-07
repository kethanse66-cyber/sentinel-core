"""SENTINEL Sec 2.5 - build 1-minute implied-volatility snapshots from clean MBP-5 data.

For each trading day and instrument (NIFTY, BANKNIFTY):
  1. As-of snapshot every minute 09:16-15:29 IST: last quote per option, last index print.
  2. Forward F from put-call parity at the 3 strikes nearest spot: F = K + (C - P) / D.
  3. IV of bid, mid and ask for every option with iv.implied_vol (Black-76 on F).
Output: C:\\quant-data\\sentinel\\iv\\<inst>\\date=YYYY-MM-DD\\iv.parquet (skips days already built).

Usage:  python build_iv.py            # build missing days
        python build_iv.py --force    # rebuild everything
"""
import glob, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from iv import implied_vol, STATUS_NAMES, OK

BASE = r"C:\quant-data\sentinel"
INST = {"nifty": ("clean", 256265), "banknifty": ("clean_banknifty", 260105)}
R = 0.065                    # discount rate; enters only through D = exp(-rT), negligible at weekly horizons
STEP = "1min"
MAX_AGE_S = 60               # quotes older than this are kept but marked stale
EXPIRY_TIME = pd.Timedelta(hours=15, minutes=30)
YEAR_S = 365.0 * 86400.0
COLS = ["instrument_token", "recv", "bid_price_1", "ask_price_1", "last_price"]


def to_ist(s):
    if pd.api.types.is_numeric_dtype(s):
        mx = s.max()
        unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        s = pd.to_datetime(s, unit=unit, utc=True)
    else:
        s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s.astype("datetime64[ns]")


def build_day(day_dir, tm_day, spot_token):
    ds = day_dir.split("date=")[-1]
    df = pd.read_parquet(day_dir, columns=COLS)
    df["recv"] = to_ist(df["recv"])
    df = df.sort_values("recv")

    opts = tm_day[tm_day["opt_type"].isin(["CE", "PE"])].copy()
    spot_rows = tm_day[~tm_day["opt_type"].isin(["CE", "PE"])]
    if len(spot_rows) == 1:
        spot_token = int(spot_rows["instrument_token"].iloc[0])
    opts["expiry_dt"] = pd.to_datetime(opts["expiry"]).dt.normalize() + EXPIRY_TIME

    day = pd.Timestamp(ds)
    grid = pd.date_range(day + pd.Timedelta(hours=9, minutes=16), day + pd.Timedelta(hours=15, minutes=29), freq=STEP)
    first, last = df["recv"].iloc[0], df["recv"].iloc[-1]
    grid = grid[(grid >= first.ceil("min")) & (grid <= last)].astype("datetime64[ns]")
    if len(grid) == 0:
        return None

    # --- spot (index last price) as-of each snapshot
    sp = df[df["instrument_token"] == spot_token][["recv", "last_price"]].dropna()
    sp = sp[sp["last_price"] > 0]
    g = pd.DataFrame({"ts": grid})
    g = pd.merge_asof(g, sp.rename(columns={"recv": "spot_ts", "last_price": "S"}),
                      left_on="ts", right_on="spot_ts", direction="backward")

    # --- option quotes as-of each snapshot
    q = df[df["instrument_token"].isin(opts["instrument_token"])][["recv", "instrument_token", "bid_price_1", "ask_price_1"]]
    left = pd.DataFrame({"ts": np.repeat(grid.values, len(opts)),
                         "instrument_token": np.tile(opts["instrument_token"].values, len(grid))}).sort_values("ts")
    snap = pd.merge_asof(left, q.rename(columns={"recv": "quote_ts"}), left_on="ts", right_on="quote_ts",
                         by="instrument_token", direction="backward")
    snap = snap.merge(opts[["instrument_token", "tradingsymbol", "strike", "opt_type", "expiry_dt"]], on="instrument_token")
    snap = snap.merge(g[["ts", "S"]], on="ts")
    snap = snap.rename(columns={"bid_price_1": "bid", "ask_price_1": "ask"})
    snap["age_s"] = (snap["ts"] - snap["quote_ts"]).dt.total_seconds()
    snap["T"] = (snap["expiry_dt"] - snap["ts"]).dt.total_seconds() / YEAR_S
    snap["D"] = np.exp(-R * snap["T"])
    snap["valid"] = (snap["bid"] > 0) & (snap["ask"] > 0) & (snap["ask"] >= snap["bid"]) & snap["age_s"].notna()
    snap["fresh"] = snap["valid"] & (snap["age_s"] <= MAX_AGE_S)
    snap["mid"] = np.where(snap["valid"], 0.5 * (snap["bid"] + snap["ask"]), np.nan)

    # --- forward from put-call parity (3 strikes nearest spot with fresh CE and PE)
    pv = snap[snap["fresh"]].pivot_table(index=["ts", "expiry_dt", "strike"], columns="opt_type", values="mid")
    pv = pv.dropna(subset=[c for c in ("CE", "PE") if c in pv.columns]) if {"CE", "PE"} <= set(pv.columns) else pv.iloc[0:0]
    fwd = pd.DataFrame(columns=["ts", "expiry_dt", "F", "fwd_src"])
    if len(pv):
        pv = pv.reset_index()
        pv = pv.merge(snap[["ts", "expiry_dt", "S", "D"]].drop_duplicates(["ts", "expiry_dt"]), on=["ts", "expiry_dt"])
        pv["F_k"] = pv["strike"] + (pv["CE"] - pv["PE"]) / pv["D"]
        pv["dist"] = (pv["strike"] - pv["S"]).abs()
        pv = pv.sort_values("dist").groupby(["ts", "expiry_dt"]).head(3)
        fwd = pv.groupby(["ts", "expiry_dt"])["F_k"].median().rename("F").reset_index()
        fwd["fwd_src"] = "parity"
    snap = snap.merge(fwd, on=["ts", "expiry_dt"], how="left")
    miss = snap["F"].isna()
    snap.loc[miss, "F"] = snap.loc[miss, "S"] / snap.loc[miss, "D"]     # fallback: spot carried at r
    snap.loc[miss, "fwd_src"] = "spot"

    # --- implied vols
    call = (snap["opt_type"] == "CE").values
    F, K, T, D = snap["F"].values, snap["strike"].values.astype(float), snap["T"].values, snap["D"].values
    for col in ("bid", "mid", "ask"):
        px = np.where(snap["valid"], snap[col].values, np.nan)
        iv_, st = implied_vol(px, F, K, T, D, call)
        snap[f"iv_{col}"] = iv_
        snap[f"st_{col}"] = st
    snap["k"] = np.log(K / F)
    snap["otm"] = np.where(call, K >= F, K < F)
    keep = ["ts", "instrument_token", "tradingsymbol", "strike", "opt_type", "expiry_dt", "T", "D", "S", "F", "fwd_src",
            "k", "otm", "bid", "ask", "mid", "age_s", "valid", "fresh", "iv_bid", "iv_mid", "iv_ask",
            "st_bid", "st_mid", "st_ask"]
    return snap[keep].sort_values(["ts", "strike", "opt_type"]).reset_index(drop=True)


def main(force=False):
    for inst, (sub, spot_token) in INST.items():
        root = os.path.join(BASE, sub)
        tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        print(f"\n===== {inst.upper()} =====")
        for d in sorted(glob.glob(os.path.join(root, "date=*"))):
            ds = d.split("date=")[-1]
            out_dir = os.path.join(BASE, "iv", inst, f"date={ds}")
            out = os.path.join(out_dir, "iv.parquet")
            if os.path.exists(out) and not force:
                print(f"{ds}  already built")
                continue
            if not glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True):
                continue
            tm_day = tm[tm["date"] == ds]
            if tm_day.empty:
                print(f"{ds}  SKIP - no token map rows for this date")
                continue
            snap = build_day(d, tm_day, spot_token)
            if snap is None:
                print(f"{ds}  SKIP - no data inside 09:16-15:29")
                continue
            os.makedirs(out_dir, exist_ok=True)
            snap.to_parquet(out, index=False)
            v = snap[snap["fresh"]]
            solved = (v["st_mid"] == OK).mean() * 100
            other = v.loc[v["st_mid"] != OK, "st_mid"].value_counts()
            other_s = ", ".join(f"{STATUS_NAMES[int(k)]} {n}" for k, n in other.items()) or "none"
            atm = v[v["otm"] & (v["st_mid"] == OK)].copy()
            atm["absk"] = atm["k"].abs()
            atm = atm.sort_values("absk").groupby("ts").head(2)
            atm_iv = atm.groupby("ts")["iv_mid"].mean().median() * 100
            sp = (v["iv_ask"] - v["iv_bid"])[v["otm"] & (v["k"].abs() < 0.01)].median() * 100
            parity = (snap.drop_duplicates("ts")["fwd_src"] == "parity").mean() * 100
            print(f"{ds}  snapshots {snap['ts'].nunique():3d}  fresh quotes {len(v):6,}  mid IV solved {solved:6.2f}%  "
                  f"(unsolved: {other_s})  ATM IV {atm_iv:5.2f}%  ATM bid-ask {sp:4.2f} vol pts  parity fwd {parity:5.1f}%")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
