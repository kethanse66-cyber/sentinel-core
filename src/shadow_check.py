"""SENTINEL live shadow - check on a REAL logged day: replay it through shadow_live.py (live code path, tick by tick)
and compare with the backtest built from the batch files (features.parquet, iv.parquet, controls.run_ctl).
Run on the PC before going live:   python shadow_check.py nifty 2026-10-15 [params.json] [report_dir]
Exit status 0 only if every check is exact; any difference is listed and the exit status is 1.
"""
import io, json, os, sys, contextlib
import numpy as np
import pandas as pd
from replay import BASE, INST, LOT, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from toxicity_features import OUT as FEAT_DIR
from risk import stack_day, second_greeks
from controls import run_ctl, cost_rates
import shadow_live as SL

inst, ds = sys.argv[1], sys.argv[2]
PARAMS = sys.argv[3] if len(sys.argv) > 3 else r"E:\sentinel\config\live_params.json"
OUTD = sys.argv[4] if len(sys.argv) > 4 else r"E:\sentinel\reports\shadow_check"
for pth in (PARAMS, os.path.join(BASE, INST[inst], f"date={ds}")):
    assert os.path.exists(pth), f"missing input: {pth}"
P = json.load(open(PARAMS)); ic = P["instruments"][inst]
lot = LOT[inst]; sub = INST[inst]
tm = pd.read_parquet(os.path.join(BASE, sub, "token_map.parquet")); tm["date"] = tm["date"].astype(str).str[:10]
opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
d = os.path.join(BASE, sub, f"date={ds}")
grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds); n = len(grid)
Fg = dict(tuple(pd.read_parquet(os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet"),
                                columns=["token", "t", "stale_lag", "p_stressed"]).groupby("token")))
toks = [t for t, a in per.items() if t in Fg and np.isfinite(a["mid"]).any()]
S = stack_day(per, toks, n); m = len(toks)
pb = np.zeros((m, n), bool); pa = np.zeros((m, n), bool); wd = np.zeros((m, n), np.int64)
for i, tok in enumerate(toks):
    g = Fg[tok].set_index("t")
    lag0 = np.nan_to_num(g["stale_lag"].reindex(range(n)).values * lot, nan=0.0)
    ps0 = np.nan_to_num(g["p_stressed"].reindex(range(n)).values, nan=0.0)
    pb[i] = lag0 <= -10; pa[i] = lag0 >= 10; wd[i] = np.where(ps0 >= 0.5, 2, 0)
ivp = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
dl, vg, known = second_greeks(ivp, toks, grid, lot)
flat = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
cb, cs = cost_rates(); big = 10 ** 12
r = run_ctl(S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"], S["tr_px"],
            S["tr_vol"], flat, QMAX, TICK, MAX_QUOTE_AGE_S, pb, pa, wd, 1, dl, vg, known, ic["lim_delta"], ic["lim_vega"],
            float(lot), cb, cs, ic["loss_limit"], P["constants"]["dm_frac"], big, big, big)
O = opts.set_index("instrument_token")
ins = [{"instrument_token": int(t), "tradingsymbol": str(O.loc[t, "tradingsymbol"]) if "tradingsymbol" in O else "",
        "strike": float(O.loc[t, "strike"]), "expiry": str(O.loc[t, "expiry"])[:10], "instrument_type": O.loc[t, "opt_type"]}
       for t in toks]
import time as _t
sh = SL.Shadow(inst, ds, ins, P, os.path.join(OUTD, inst, ds, _t.strftime("%Y%m%dT%H%M%S")), "check")
sh.debug = True
with contextlib.redirect_stdout(io.StringIO()):
    reg = os.path.join(BASE, INST["nifty"], f"date={ds}") if sh.hmm_tok else None   # BANKNIFTY: NIFTY regime index
    rep = SL.run_offline(sh, d, reg)
Lf = np.array(sh.eng.fills, dtype=float).reshape(-1, 5)
B = np.column_stack([r[0], r[1], r[2], r[3], r[4]]).astype(float)
srt = lambda A: A[np.lexsort((A[:, 2], A[:, 0], A[:, 1]))]
D = sh.dbg
marks = np.array([per[t]['mid'][np.flatnonzero(np.isfinite(per[t]['mid']))[-1]] for t in toks])
net_b = float(((r[6] + r[5] * marks) * lot).sum() - r[7])
checks = {
    "fill records": B.shape == Lf.shape and np.array_equal(srt(B)[:, [0, 1, 2, 4]], srt(Lf)[:, [0, 1, 2, 4]])
                    and np.allclose(srt(B)[:, 3], srt(Lf)[:, 3], atol=1e-9),
    "inventory": list(r[5]) == sh.eng.q, "cash": bool(np.allclose(r[6], sh.eng.cash)), "costs": bool(np.isclose(r[7], sh.eng.cost)),
    "events": [(int(a), int(c)) for a, c in zip(r[8], r[9])] == [(e[0], e[1]) for e in sh.eng.events],
    "bid pull": bool(np.array_equal(D["pb"], pb)), "ask pull": bool(np.array_equal(D["pa"], pa)),
    "widen": bool(np.array_equal(D["wd"], wd)), "Greeks known": bool(np.array_equal(D["known"], known)),
    "net P&L": abs(net_b - rep["net_pnl_rs"]) < 1e-6}
print(f"{inst} {ds}: {len(B):,} backtest fills vs {len(Lf):,} live-code fills")
for k, v in checks.items():
    print(f"  {'PASS' if v else 'FAIL'}  {k}")
if not checks["fill records"]:
    bf = set(map(tuple, B[:, :3].astype(int))); lf = set(map(tuple, Lf[:, :3].astype(int)))
    print(f"  identical (option, second, side): {len(bf & lf):,}  only backtest: {len(bf - lf):,}  only live: {len(lf - bf):,}")
    for k in ("pb", "pa"):
        x = D[k] != (pb if k == "pb" else pa)
        print(f"  {k} differs on {int(x.sum()):,} option-seconds; first at option {np.argwhere(x)[0][0] if x.any() else '-'}, "
              f"second {np.argwhere(x)[0][1] if x.any() else '-'}")
print(f"net P&L backtest {net_b:,.0f} vs live code {rep['net_pnl_rs']:,.0f}; order actions wanted {rep['order_actions_wanted']:,}")
sys.exit(0 if all(checks.values()) else 1)
