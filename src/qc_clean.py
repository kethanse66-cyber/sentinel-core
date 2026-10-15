"""Quality report for cleaned MBP-5 data (NIFTY + BANKNIFTY). Read-only: never modifies data."""
import glob, os, re
import numpy as np
import pandas as pd

BASE = r"C:\quant-data\sentinel"
INST = {"NIFTY": "clean", "BANKNIFTY": "clean_banknifty"}
OUT = r"E:\sentinel\reports\qc_clean.csv"

def to_ist(s):
    if pd.api.types.is_numeric_dtype(s):
        mx = s.max()
        unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        s = pd.to_datetime(s, unit=unit, utc=True)
    else:
        s = pd.to_datetime(s)
    if s.dt.tz is not None:
        s = s.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    return s

def best_col(cols, side):
    c = [x for x in cols if re.search(side, x, re.I) and re.search(r"(price|px)", x, re.I)]
    if not c: return None
    return sorted(c, key=lambda x: int(re.findall(r"\d+", x)[0]) if re.findall(r"\d+", x) else 99)[0]

rows, shown = [], False
for name, sub in INST.items():
    root = os.path.join(BASE, sub)
    tm_path = os.path.join(root, "token_map.parquet")
    tm = pd.read_parquet(tm_path) if os.path.exists(tm_path) else None
    for d in sorted(glob.glob(os.path.join(root, "date=*"))):
        ds = d.split("date=")[-1]
        files = glob.glob(os.path.join(d, "**", "*.parquet"), recursive=True)
        if not files: continue
        df = pd.read_parquet(d)
        if not shown:
            print("\nSCHEMA:", list(df.columns), "\n"); shown = True
        tok = "instrument_token" if "instrument_token" in df.columns else next((c for c in df.columns if "token" in c.lower()), None)
        tcol = "recv" if "recv" in df.columns else next((c for c in df.columns if "time" in c.lower()), None)
        bid, ask = best_col(df.columns, "bid|buy"), best_col(df.columns, "ask|sell|offer")
        t = to_ist(df[tcol]).sort_values()
        secs = t.dt.hour * 3600 + t.dt.minute * 60 + t.dt.second
        mins = set(((secs - 33300) // 60).clip(0, 374))
        gaps = t.diff().dt.total_seconds()
        r = {"inst": name, "date": ds, "rows": len(df),
             "first": t.iloc[0].strftime("%H:%M:%S"), "last": t.iloc[-1].strftime("%H:%M:%S"),
             "missing_minutes": 375 - len(mins), "max_gap_s": round(gaps.max(), 1),
             "dup_rows_%": round(100 * df.duplicated().mean(), 3) if len(df) < 3e6 else -1}
        if tok:
            r["tokens"] = df[tok].nunique()
            if tm is not None and "date" in tm.columns:
                exp = set(tm.loc[tm["date"].astype(str).str[:10] == ds, "instrument_token"])
                r["tokens_expected"] = len(exp)
                r["tokens_silent"] = len(exp - set(df[tok]))
            r["min_rows_per_token"] = int(df.groupby(tok).size().min())
        if bid and ask:
            b, a = df[bid].astype(float), df[ask].astype(float)
            both = (b > 0) & (a > 0)
            r["no_quote_%"] = round(100 * (~both).mean(), 2)
            r["crossed_%"] = round(100 * (both & (b >= a)).mean(), 4)
            r["median_spread"] = round((a - b)[both].median(), 2)
        rows.append(r); print(name, ds, f"{len(df):,}", flush=True)

rep = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(rep.to_string(index=False))
flags = []
for _, r in rep.iterrows():
    tag = f"{r['inst']} {r['date']}"
    if r["missing_minutes"] > 5: flags.append(f"{tag}: {r['missing_minutes']} minutes with no data")
    if r["max_gap_s"] > 60: flags.append(f"{tag}: feed gap {r['max_gap_s']}s")
    if r.get("tokens_silent", 0) and r["tokens_silent"] > 0: flags.append(f"{tag}: {int(r['tokens_silent'])} tokens never updated")
    if r.get("crossed_%", 0) > 0.01: flags.append(f"{tag}: crossed book {r['crossed_%']}%")
    if r["dup_rows_%"] > 0.1: flags.append(f"{tag}: duplicates {r['dup_rows_%']}%")
print("\nFLAGS:" if flags else "\nFLAGS: none - all days pass")
for f in flags: print("  -", f)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
rep.to_csv(OUT, index=False)
print("\nSaved", OUT)
