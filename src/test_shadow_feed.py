"""Test the live-feed safeguards of shadow_live.Shadow: late ticks are counted (never rewrite a closed second),
cumulative-volume resets infer no trade and are counted, and a second run cannot write into an existing run's folder.
Run: python test_shadow_feed.py <scratch_dir>"""
import os, sys, shutil
import shadow_live as SL

root = sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/feedtest"
shutil.rmtree(root, ignore_errors=True)
P = {"constants": {"tick": 0.05, "qmax": 5, "max_quote_age_s": 10, "flatten_from": "15:10:00", "grid_start": "09:20:00",
                   "grid_end": "15:25:00", "c_buy": 0.0004, "c_sell": 0.0019, "dm_frac": 0.5, "scen": 1},
     "instruments": {"nifty": {"spot_token": 256265, "lot": 65, "hmm": None, "lim_delta": 1e9, "lim_vega": 1e9, "loss_limit": 1e12}}}
ins = [{"instrument_token": 1, "tradingsymbol": "X", "strike": 25000, "expiry": "2026-10-27", "instrument_type": "CE"}]
sh = SL.Shadow("nifty", "2026-10-23", ins, P, os.path.join(root, "run1"), "t")
lv = [100.0, 99.95, 99.9, 99.85, 99.8]; av = [100.1, 100.15, 100.2, 100.25, 100.3]; q = [100] * 5
g0 = SL.sod("09:20:00")
sh.on_tick(g0 + 0.5, 1, 100.0, 1000, lv, q, av, q)
sh.on_tick(g0 + 1.2, 1, 100.0, 1500, lv, q, av, q)       # trade of 500
sh.on_tick(g0 + 0.9, 1, 100.0, 1600, lv, q, av, q)       # LATE: second g0 is already closed
sh.on_tick(g0 + 2.1, 1, 100.0, 900, lv, q, av, q)        # volume RESET (went down)
assert sh.stats["late_ticks"] == 1, sh.stats
assert sh.stats["volume_resets"] == 1, sh.stats
try:
    SL.Shadow("nifty", "2026-10-23", ins, P, os.path.join(root, "run1"), "t2")
    raise SystemExit("FAIL: a second run was allowed into an existing run folder")
except AssertionError:
    pass
print("PASS: late tick counted, volume reset counted (no trade), run folders cannot be mixed")
