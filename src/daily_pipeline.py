"""daily_pipeline.py - clean new raw MBP-5 days (NIFTY + BANKNIFTY) on the laptop.
Same rules as ec2_pipeline/src/clean_day.py and token_map.py. Skips days already cleaned and today."""
import json, sys
from datetime import date
from pathlib import Path
import pandas as pd, pyarrow as pa, pyarrow.parquet as pq

BASE = Path(r"C:\quant-data\sentinel")
INST = {  # name: (raw dir, clean dir, spot token, spot symbol)
    "nifty":     (BASE / "raw/nifty",     BASE / "clean",           256265, "NIFTY 50"),
    "banknifty": (BASE / "raw/banknifty", BASE / "clean_banknifty", 260105, "NIFTY BANK"),
}
TODAY = date.today().isoformat()
INCLUDE_TODAY = "--today" in sys.argv

def clean(df):                                   # identical to clean_day.py
    recv = pd.to_datetime(df["local_received_at"], errors="coerce").dt.tz_localize(None)
    mins = recv.dt.hour * 60 + recv.dt.minute
    r1 = ~((mins >= 555) & (mins <= 930))
    r2 = ~r1 & (df["exchange_timestamp"].dt.normalize() != recv.dt.normalize())
    keep = ~r1 & ~r2
    out = df[keep].copy(); out["recv"] = recv[keep]
    return out, int(r1.sum()), int(r2.sum()), int(keep.sum())

def token_map(raw, clean_dir, spot_token, spot_sym):   # identical logic to token_map.py
    rows = []
    for f in sorted((raw / "_manifests").glob("universe_*.json")):
        d = json.load(open(f))
        ds = d.get("date") or f.stem.replace("universe_", "").split("_")[0]
        for x in d.get("instruments") or d.get("options") or d.get("universe") or []:
            rows.append(dict(date=str(ds), instrument_token=int(x["instrument_token"]), tradingsymbol=x.get("tradingsymbol"),
                             strike=x.get("strike"), expiry=x.get("expiry"), opt_type=x.get("instrument_type") or x.get("opt_type")))
        rows.append(dict(date=str(ds), instrument_token=spot_token, tradingsymbol=spot_sym, strike=None, expiry=None, opt_type="SPOT"))
    tm = pd.DataFrame(rows)
    if len(tm):
        clean_dir.mkdir(parents=True, exist_ok=True)
        tm.to_parquet(clean_dir / "token_map.parquet", index=False)
    return tm

for name, (raw, cdir, spot_tok, spot_sym) in INST.items():
    print(f"\n===== {name.upper()} =====")
    if not raw.exists():
        print("no raw folder, skipped"); continue
    tm = token_map(raw, cdir, spot_tok, spot_sym)
    print(f"token map: {len(tm):,} rows, {tm['date'].nunique() if len(tm) else 0} dates")
    for src in sorted(raw.glob("date=*")):
        ds = src.name.split("=")[1]
        dst = cdir / src.name
        if dst.exists() and any(dst.glob("*.parquet")):
            continue                                            # already cleaned
        if ds == TODAY and not INCLUDE_TODAY:
            print(f"{ds}  skipped (today, logger may still be writing)"); continue
        out_sess = mism = kept = bad = files = 0
        for f in sorted(src.glob("*.parquet")):
            try:
                df = pq.read_table(f).to_pandas()
            except Exception:
                bad += 1; continue
            out, a, b, c = clean(df)
            out_sess += a; mism += b; kept += c
            if len(out):
                dst.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.Table.from_pandas(out, preserve_index=False), dst / f.name); files += 1
        tag = "WEEKEND/HOLIDAY - no session rows" if kept == 0 else "cleaned"
        print(f"{ds}  {tag:34s} kept {kept:>10,}  outside-session {out_sess:>9,}  date-mismatch {mism:>7,}  files {files:>5}  unreadable {bad}")
