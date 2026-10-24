"""Test: a raw tick day replayed through shadow_live.py (tick by tick, live code path) must match the batch
pipeline (build_iv -> toxicity_features -> regime_hmm forward filter -> risk.second_greeks -> controls.run_ctl).

Builds a synthetic logger-format day (index + 8 options, ticks at irregular times, stale stretches, trades),
writes it as parquet, runs both paths and compares the signals and the fills.
Run: python test_shadow_offline.py <scratch_dir>
"""
import json, math, os, sys
import numpy as np
import pandas as pd
from scipy.stats import norm

DAY = "2026-10-15"; EXP = "2026-10-20"; SPOT_TOK = 256265; LOT = 65


def bs(S, K, T, sig, call):
    d1 = (np.log(S / K) + 0.5 * sig * sig * T) / (sig * np.sqrt(T)); d2 = d1 - sig * np.sqrt(T)
    return np.where(call, S * norm.cdf(d1) - K * norm.cdf(d2), K * norm.cdf(-d2) - S * norm.cdf(-d1))


def make_day(root, seed=1):
    rng = np.random.default_rng(seed)
    t0 = pd.Timestamp(DAY + " 09:14:00"); t1 = pd.Timestamp(DAY + " 15:30:00")
    secs = int((t1 - t0).total_seconds())
    S = 25000 * np.exp(np.cumsum(rng.normal(0, 0.00008, secs)) + np.where(np.arange(secs) > 12000, rng.normal(0, 0.0002, secs).cumsum(), 0))
    strikes = [24900, 25000, 25100, 25200]; toks = []; rows = []
    T_of = lambda k: ((pd.Timestamp(EXP + " 15:30") - (t0 + pd.Timedelta(seconds=k))).total_seconds()) / (365 * 86400)
    # index ticks ~ every second (with a 20 s gap)
    for k in range(secs):
        if 9000 <= k < 9020:
            continue
        rows.append((SPOT_TOK, t0 + pd.Timedelta(seconds=k + rng.uniform(0, 0.9)), round(S[k], 2), np.nan, [0] * 5, [0] * 5, [0] * 5, [0] * 5))
    tm = []
    for j, K in enumerate(strikes):
        for typ in ("CE", "PE"):
            tok = 1000 + 2 * j + (typ == "PE"); toks.append(tok)
            tm.append({"date": DAY, "instrument_token": tok, "tradingsymbol": f"NIFTY{K}{typ}", "strike": float(K),
                       "expiry": EXP, "opt_type": typ})
            vol = 0; last = None
            for k in range(0, secs):
                if rng.random() > 0.55:                        # options update irregularly -> stale quotes
                    continue
                if 15000 <= k < 15040 and j < 3:               # a dead-feed stretch for most options
                    continue
                p = float(bs(S[k], K, T_of(k), 0.13, typ == "CE"))
                mid = max(round(p / 0.05) * 0.05, 0.1)
                bb, ba = round(mid - 0.05, 2), round(mid + 0.05, 2)
                bp = [round(bb - 0.05 * i, 2) for i in range(5)]; ap = [round(ba + 0.05 * i, 2) for i in range(5)]
                bq = list(rng.integers(65, 3000, 5)); aq = list(rng.integers(65, 3000, 5))
                if rng.random() < 0.02:
                    bp[0] = 0.0                                # an invalid tick now and then
                tr = rng.random() < 0.5
                lp = (bb if rng.random() < 0.5 else ba) if tr else (last or mid)
                vol += int(rng.integers(65, 2000)) if tr else 0
                last = lp
                rows.append((tok, t0 + pd.Timedelta(seconds=k + rng.uniform(0, 0.99)), lp, float(vol), bp, bq, ap, aq))
    df = pd.DataFrame({"instrument_token": [r[0] for r in rows],
                       "recv": pd.to_datetime([r[1] for r in rows]).tz_localize("Asia/Kolkata").tz_convert("UTC").asi8,
                       "last_price": [r[2] for r in rows], "volume_traded": [r[3] for r in rows]})
    for s, idx in (("bid", (4, 5)), ("ask", (6, 7))):
        for i in range(5):
            df[f"{s}_price_{i + 1}"] = [r[idx[0]][i] for r in rows]; df[f"{s}_qty_{i + 1}"] = [float(r[idx[1]][i]) for r in rows]
    df = df.sort_values("recv")
    d = os.path.join(root, "clean", f"date={DAY}"); os.makedirs(d, exist_ok=True)
    df.to_parquet(os.path.join(d, "part-0.parquet"), index=False)
    tmdf = pd.DataFrame(tm + [{"date": DAY, "instrument_token": SPOT_TOK, "tradingsymbol": "NIFTY 50", "strike": 0.0,
                               "expiry": None, "opt_type": "EQ"}])
    tmdf.to_parquet(os.path.join(root, "clean", "token_map.parquet"), index=False)
    return d, tmdf, toks


def main(root):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_iv, toxicity_features as TF, regime_hmm as RH, risk
    from hmmlearn.hmm import GaussianHMM
    from export_live_params import export_hmm
    from controls import run_ctl, cost_rates
    from queue_model import day_arrays
    import shadow_live as SL
    d, tmdf, toks = make_day(root)
    for mod in (build_iv, TF, RH, risk):
        if hasattr(mod, "BASE"):
            mod.BASE = root
    # ---- batch pipeline
    snap = build_iv.build_day(d, tmdf, SPOT_TOK)
    ivd = os.path.join(root, "iv", "nifty", f"date={DAY}"); os.makedirs(ivd, exist_ok=True)
    ivp = os.path.join(ivd, "iv.parquet"); snap.to_parquet(ivp, index=False)
    F, _ = TF.day_features("nifty", d, DAY, tmdf)
    # HMM trained on synthetic history, exported exactly as the live params
    rng = np.random.default_rng(3); days = []
    for k in range(30):
        Sx = 25000 * np.exp(np.cumsum(rng.normal(0, 0.0005 * (3 if k % 4 == 0 else 1), 375)))
        days.append(RH.bar_features(pd.DataFrame({"ts": np.arange(375), "spot": Sx, "atm_iv": np.nan})).dropna(subset=RH.FEATS))
    T = pd.concat(days, ignore_index=True)
    X = np.column_stack([RH.rank_normal(T[c].values, T[c].values) for c in RH.FEATS])
    model = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, random_state=0).fit(X, lengths=[len(b) for b in days])
    st = int(np.argmax(model.means_[:, 1])); hmm = export_hmm(model, st, T, "synthetic")
    B = RH.logged_minutes("nifty", d, DAY)
    ok = B[RH.FEATS].notna().all(axis=1).values
    p = np.full(len(B), np.nan)
    p[ok] = RH.forward_filter(model, np.column_stack([RH.rank_normal(T[c].values, B[c].values[ok]) for c in RH.FEATS]))[:, st]
    grid = TF.grid_for(DAY); n = len(grid)
    idx = np.searchsorted(B["ts"].values, grid.values, side="right") - 1
    p_sec = np.where(idx >= 0, p[np.clip(idx, 0, len(p) - 1)], np.nan)
    opts = tmdf[tmdf["opt_type"].isin(["CE", "PE"])]
    g2, per, _ = day_arrays(d, set(opts["instrument_token"]), DAY)
    toks_b = [t for t in opts["instrument_token"] if t in per]
    S = risk.stack_day(per, toks_b, n); m = len(toks_b)
    Fg = dict(tuple(F.groupby("token")))
    pb = np.zeros((m, n), bool); pa = np.zeros((m, n), bool); wd = np.zeros((m, n), np.int64); lagB = np.full((m, n), np.nan)
    for i, tok in enumerate(toks_b):
        g = Fg[tok].set_index("t"); lag = g["stale_lag"].reindex(range(n)).values; lagB[i] = lag
        lag0 = np.nan_to_num(lag * LOT, nan=0.0); pb[i] = lag0 <= -10; pa[i] = lag0 >= 10
        wd[i] = np.where(np.nan_to_num(p_sec, nan=0.0) >= 0.5, 2, 0)
    dl, vg, known = risk.second_greeks(ivp, toks_b, grid, LOT)
    params = {"constants": {"tick": 0.05, "qmax": 5, "max_quote_age_s": 10, "flatten_from": "15:10:00",
                            "grid_start": "09:20:00", "grid_end": "15:25:00", "c_buy": cost_rates()[0], "c_sell": cost_rates()[1],
                            "dm_frac": 0.5, "scen": 1},
              "instruments": {"nifty": {"spot_token": SPOT_TOK, "lot": LOT, "hmm": hmm, "lim_delta": 400.0,
                                        "lim_vega": 3000.0, "loss_limit": 1e12}}}
    flat = int((pd.Timestamp(DAY + " 15:10:00") - grid[0]).total_seconds())
    cb, cs = cost_rates()
    r = run_ctl(S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"], S["tr_px"],
                S["tr_vol"], flat, 5, 0.05, 10, pb, pa, wd, 1, dl, vg, known, 400.0, 3000.0, float(LOT), cb, cs,
                1e12, 0.5, 10 ** 12, 10 ** 12, 10 ** 12)
    # ---- live path, tick by tick
    ins = [{"instrument_token": int(t), "tradingsymbol": "", "strike": float(opts.set_index("instrument_token").loc[t, "strike"]),
            "expiry": EXP, "instrument_type": opts.set_index("instrument_token").loc[t, "opt_type"]} for t in toks_b]
    sh = SL.Shadow("nifty", DAY, ins, params, os.path.join(root, "shadow", "run"), "test")
    sh.debug = True
    rep = SL.run_offline(sh, d)
    # ---- compare: STRICT, everything asserted
    Lf = np.array(sh.eng.fills, dtype=float).reshape(-1, 5)
    B = np.column_stack([r[0], r[1], r[2], r[3], r[4]]).astype(float)
    srt = lambda A: A[np.lexsort((A[:, 2], A[:, 0], A[:, 1]))]
    fills_equal = lambda A, Bb: A.shape == Bb.shape and np.array_equal(A[:, [0, 1, 2, 4]], Bb[:, [0, 1, 2, 4]]) \
        and np.allclose(A[:, 3], Bb[:, 3], atol=1e-9)
    D = sh.dbg
    checks = {
        "fill records (option, second, side, price, flatten)": fills_equal(srt(B), srt(Lf)),
        "final inventory per option": list(r[5]) == sh.eng.q,
        "cash per option": np.allclose(r[6], sh.eng.cash),
        "costs": np.isclose(r[7], sh.eng.cost),
        "events (codes and times)": [(int(a), int(c)) for a, c in zip(r[8], r[9])] == [(e[0], e[1]) for e in sh.eng.events],
        "per-second mids": np.array_equal(np.isnan(sh.mids), np.isnan(S["mid"].astype(np.float32)))
                           and np.allclose(np.nan_to_num(sh.mids.astype(float)), np.nan_to_num(S["mid"].astype(np.float32).astype(float))),
        "bid pull signal": np.array_equal(D["pb"], pb), "ask pull signal": np.array_equal(D["pa"], pa),
        "widen signal": np.array_equal(D["wd"], wd), "risk Greeks known": np.array_equal(D["known"], known),
        "risk delta per lot": np.allclose(D["dl"], dl, atol=1e-9),
    }
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    net_b = ((r[6] + r[5] * sh.marks()) * LOT).sum() - r[7]
    checks["net P&L"] = abs(net_b - rep["net_pnl_rs"]) < 1e-6
    print(f"  {'PASS' if checks['net P&L'] else 'FAIL'}  net P&L ({net_b:,.2f} vs {rep['net_pnl_rs']:,.2f})")
    # mutation check: one changed fill price must be caught
    M = srt(Lf).copy(); M[len(M) // 2, 3] += 0.05
    assert not fills_equal(srt(B), M), "test is blind: a changed fill price was not detected"
    print("  PASS  mutation check (a 1-tick price change in one fill is detected)")
    assert all(checks.values()), "live shadow differs from the batch pipeline: " + ", ".join(k for k, v in checks.items() if not v)
    print(f"PASS: live shadow == batch pipeline on {len(B):,} fills, every check exact")
    return locals()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/claude-0/shadowtest")
