"""SENTINEL Oct 21: operational controls ("emergency brakes") on top of frozen D + the frozen risk layer.

Base = frozen D with the portfolio risk layer frozen on Oct 20 (delta 30% + vega 30% of the median day's peak).
Brakes added here, each switched on in turn so its effect is visible:
  1. DAILY LOSS LIMIT  - mark-to-market P&L (cash + inventory at mid, minus NSE costs so far) checked every second.
                         Below -LOSS_X x the median dev-day loss of the base -> HALT: no quotes for the rest of day.
  2. PANIC-FLATTEN     - on halt, every open position is closed at once by crossing the spread
                         (sell longs at the bid, buy back shorts at the ask). Costs the spread, risk goes to zero.
  3. DEAD-MAN SWITCH   - whole-feed check: if fewer than DM_FRAC of options have a fresh book, ALL quotes are
                         pulled until the feed recovers (the per-option 10 s age rule already exists in the engine).
  4. ORDER-RATE BREAKER- every order action (new quote, price change, cancel) uses budget. Zerodha Kite Connect
                         limits: 10 orders/s, 400/min, 5,000/day per account (forum, Zerodha staff; treated here as
                         applying to every action - modifications may be counted differently, stated as assumption).
                         With no budget left, an existing order is simply left where it is (no action possible).
  5. EVENT LOG         - every brake event is appended to reports/event_log.csv; each line carries the SHA-256 of
                         the previous line, so any later edit breaks the chain (tamper-evident, append-only).
With every brake off, the engine must equal risk.run_port fill for fill (checked every day).
Output: E:\\sentinel\\reports\\controls_daily.csv, controls.csv, event_log.csv
"""
import glob, hashlib, os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty
from robustness_d import _cancel, STALE_RS, STRESS_P, STRESS_W
from costs import fill_costs, RATES
from toxicity_features import OUT as FEAT_DIR
from strategy_d import DEV_LAST_DAY
from risk import run_port, stack_day, second_greeks

SCEN_PROP = 1
RISK_D, RISK_V = 0.30, 0.30        # frozen Oct 20 risk layer
LOSS_X = 1.5                       # halt below 1.5 x the median development-day loss of the base
DM_FRAC = 0.5                      # dead-man: pull everything if < 50% of options have a fresh book
KITE = (10, 400, 5000)             # orders per second / minute / day
EV = {1: "HALT_LOSS_LIMIT", 2: "FLATTEN", 3: "FLATTEN_NO_PRICE", 4: "FEED_DEAD_ON", 5: "FEED_DEAD_OFF",
      6: "RATE_SECOND_LIMIT", 7: "RATE_MINUTE_LIMIT", 8: "RATE_DAY_EXHAUSTED"}
CONFIGS = [  # name, loss limit on, dead-man on, rate limits on
    ("base (D + risk layer)", False, False, False),
    ("+ loss limit & flatten", True, False, False),
    ("+ dead-man", True, True, False),
    ("+ Kite order limits (all)", True, True, True)]


@njit(cache=True)
def _breach(x, dx, lim):
    y = x + dx
    return abs(y) > lim and abs(y) > abs(x)


@njit(cache=True)
def run_ctl(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
            pull_b, pull_a, widen, scen, dl, vg, known, lim_d, lim_v, lot, c_buy, c_sell,
            loss_lim, dm_frac, r_sec, r_min, r_day):
    """risk.run_port + brakes. loss_lim > 0 (Rs) or inf; dm_frac in [0,1] (0 = off); r_* order budgets (big = off).
    Returns fills (option, time, side, price, is_flatten), inventory, cash, cost, events (time, code, value),
    order actions used, halt time (-1 = none), seconds with feed dead."""
    m, n = mid.shape
    cap = m * n * 2 + m * qmax + 8          # normal fills (<= 2 per option-second) + one full flatten
    f_i = np.empty(cap, np.int64); f_t = np.empty(cap, np.int64); f_side = np.empty(cap, np.int64)
    f_px = np.empty(cap, np.float64); f_fl = np.zeros(cap, np.bool_)
    nf = 0
    ecap = n * 4 + 4 * m + 16
    ev_t = np.empty(ecap, np.int64); ev_c = np.empty(ecap, np.int64); ev_v = np.empty(ecap)
    ne = 0
    q = np.zeros(m, np.int64); cash = np.zeros(m); cost = 0.0
    b_px = np.full(m, np.nan); b_ahead = np.zeros(m); b_Q = np.zeros(m)
    a_px = np.full(m, np.nan); a_ahead = np.zeros(m); a_Q = np.zeros(m)
    last_mid = np.full(m, np.nan); noprice_logged = np.zeros(m, np.bool_); over_cancels = 0
    halted = False; halt_t = -1; dead = False; dead_s = 0
    used_day = 0; used_min = 0; cur_min = -1; day_flag = False; min_flag = -1; sec_flag_min = -1
    for t in range(n - 1):
        # ---- portfolio state at start of second t ----
        Dp = 0.0; Vp = 0.0; mtm = 0.0; nfresh = 0
        for i in range(m):
            Dp += q[i] * dl[i, t]; Vp += q[i] * vg[i, t]
            if not np.isnan(mid[i, t]):
                last_mid[i] = mid[i, t]
            mtm += cash[i] * lot
            if q[i] != 0 and not np.isnan(last_mid[i]):
                mtm += q[i] * last_mid[i] * lot
            if np.isfinite(mid[i, t]) and np.isfinite(bb[i, t]) and np.isfinite(ba[i, t]) and bb[i, t] > 0 \
                    and ba[i, t] > bb[i, t] and np.isfinite(age[i, t]) and age[i, t] <= max_age:
                nfresh += 1
        pnl = mtm - cost
        s = t + 1
        # ---- brake 1 + 2: loss limit -> halt -> panic-flatten at second s ----
        if not halted and pnl < -loss_lim:
            halted = True; halt_t = t
            assert ne < ecap
            ev_t[ne] = t; ev_c[ne] = 1; ev_v[ne] = pnl; ne += 1
        if halted:                               # flatten now; positions without a price are retried every second
            for i in range(m):
                b_px[i] = np.nan; a_px[i] = np.nan
                if q[i] > 0:
                    px = bb[i, s]
                elif q[i] < 0:
                    px = ba[i, s]
                else:
                    continue
                okbook = np.isfinite(bb[i, s]) and np.isfinite(ba[i, s]) and bb[i, s] > 0 and ba[i, s] > bb[i, s] \
                    and np.isfinite(age[i, s]) and age[i, s] <= max_age
                if not okbook or not np.isfinite(px) or px <= 0:      # only flatten into a fresh, valid book
                    if not noprice_logged[i]:
                        noprice_logged[i] = True
                        assert ne < ecap
                        ev_t[ne] = s; ev_c[ne] = 3; ev_v[ne] = i; ne += 1
                    continue
                side = -1 if q[i] > 0 else 1
                k = abs(q[i])
                for _ in range(k):
                    assert nf < cap
                    f_i[nf] = i; f_t[nf] = s; f_side[nf] = side; f_px[nf] = px; f_fl[nf] = True; nf += 1
                    cash[i] -= side * px
                    cost += px * lot * (c_buy if side > 0 else c_sell)
                q[i] = 0
                assert ne < ecap
                ev_t[ne] = s; ev_c[ne] = 2; ev_v[ne] = i; ne += 1
            continue
        # ---- brake 3: whole-feed dead-man ----
        feed_dead = dm_frac > 0 and nfresh < dm_frac * m
        if feed_dead != dead:
            assert ne < ecap
            ev_t[ne] = t; ev_c[ne] = 4 if feed_dead else 5; ev_v[ne] = nfresh; ne += 1
            dead = feed_dead
        if dead:
            dead_s += 1
        # ---- brake 4: order budgets ----
        mn = t // 60
        if mn != cur_min:
            cur_min = mn; used_min = 0
        used_sec = 0
        for i in range(m):
            mi = mid[i, t]
            live = not (np.isnan(mi) or np.isnan(bb[i, t]) or np.isnan(ba[i, t]) or age[i, t] > max_age)
            want_b = np.nan; want_a = np.nan
            if live and not dead:
                k = widen[i, t]
                bid = np.floor((bb[i, t] - k * tick) / tick + 1e-9) * tick
                ask = np.ceil((ba[i, t] + k * tick) / tick - 1e-9) * tick
                if bid > ba[i, t] - tick:
                    bid = ba[i, t] - tick
                if ask < bb[i, t] + tick:
                    ask = bb[i, t] + tick
                qb = q[i] < qmax; qa = q[i] > -qmax
                if t >= flat_from:
                    qb = q[i] < 0; qa = q[i] > 0
                if qb and bid > 0 and not pull_b[i, t]:
                    want_b = bid
                if qa and not pull_a[i, t]:
                    want_a = ask
            if not np.isnan(want_b) and (_breach(Dp, dl[i, t], lim_d) or _breach(Vp, vg[i, t], lim_v)):
                want_b = np.nan
            if not np.isnan(want_a) and (_breach(Dp, -dl[i, t], lim_d) or _breach(Vp, -vg[i, t], lim_v)):
                want_a = np.nan
            if not known[i, t] and (lim_d < np.inf or lim_v < np.inf):
                if not np.isnan(want_b) and q[i] >= 0:
                    want_b = np.nan
                if not np.isnan(want_a) and q[i] <= 0:
                    want_a = np.nan
            # bid side: does this second need an order action?
            act_b = (np.isnan(want_b) and not np.isnan(b_px[i])) or \
                    (not np.isnan(want_b) and (np.isnan(b_px[i]) or abs(want_b - b_px[i]) > tick * 0.01))
            if act_b and np.isnan(want_b):   # CANCEL: always allowed (emergency priority); counted
                used_sec += 1; used_min += 1; used_day += 1
                if used_sec > r_sec or used_min > r_min or used_day > r_day:
                    over_cancels += 1
                b_px[i] = np.nan
            elif act_b:
                if used_sec < r_sec and used_min < r_min and used_day < r_day:
                    used_sec += 1; used_min += 1; used_day += 1
                    if np.isnan(want_b):
                        b_px[i] = np.nan
                    else:
                        b_px[i] = want_b; Q = level_qty(bpx[i, :, t], bqt[i, :, t], b_px[i], True, tick)
                        b_ahead[i] = 1e18 if Q < 0 else Q; b_Q[i] = Q
                else:   # no budget: the existing order (if any) stays where it is
                    if used_day >= r_day and not day_flag:
                        day_flag = True; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 8; ev_v[ne] = used_day; ne += 1
                    elif used_min >= r_min and min_flag != mn:
                        min_flag = mn; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 7; ev_v[ne] = used_min; ne += 1
                    elif used_sec >= r_sec and sec_flag_min != mn:
                        sec_flag_min = mn; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 6; ev_v[ne] = used_sec; ne += 1
            act_a = (np.isnan(want_a) and not np.isnan(a_px[i])) or \
                    (not np.isnan(want_a) and (np.isnan(a_px[i]) or abs(want_a - a_px[i]) > tick * 0.01))
            if act_a and np.isnan(want_a):   # CANCEL: always allowed (emergency priority); counted
                used_sec += 1; used_min += 1; used_day += 1
                if used_sec > r_sec or used_min > r_min or used_day > r_day:
                    over_cancels += 1
                a_px[i] = np.nan
            elif act_a:
                if used_sec < r_sec and used_min < r_min and used_day < r_day:
                    used_sec += 1; used_min += 1; used_day += 1
                    if np.isnan(want_a):
                        a_px[i] = np.nan
                    else:
                        a_px[i] = want_a; Q = level_qty(apx[i, :, t], aqt[i, :, t], a_px[i], False, tick)
                        a_ahead[i] = 1e18 if Q < 0 else Q; a_Q[i] = Q
                else:
                    if used_day >= r_day and not day_flag:
                        day_flag = True; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 8; ev_v[ne] = used_day; ne += 1
                    elif used_min >= r_min and min_flag != mn:
                        min_flag = mn; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 7; ev_v[ne] = used_min; ne += 1
                    elif used_sec >= r_sec and sec_flag_min != mn:
                        sec_flag_min = mn; assert ne < ecap; ev_t[ne] = t; ev_c[ne] = 6; ev_v[ne] = used_sec; ne += 1
            # ---- fills in second s (identical to run_ds / run_port) ----
            if not np.isnan(b_px[i]):
                at_p = 0.0; through = False
                for j in range(tr_start[i, s], tr_start[i, s + 1]):
                    if abs(tr_px[j] - b_px[i]) < tick * 0.01:
                        at_p += tr_vol[j]
                    elif tr_px[j] < b_px[i] - 1e-9:
                        through = True
                filled = through or (not np.isnan(ba[i, s]) and ba[i, s] <= b_px[i] + 1e-9)
                if not filled:
                    filled = at_p > b_ahead[i]
                    if not filled:
                        b_ahead[i] -= at_p
                        Qo = level_qty(bpx[i, :, s], bqt[i, :, s], b_px[i], True, tick)
                        if Qo == 0.0 and not np.isnan(bb[i, s]) and b_px[i] > bb[i, s] + 1e-9:
                            b_ahead[i] = 0.0
                        elif Qo >= 0 and b_Q[i] >= 0:
                            b_ahead[i] = _cancel(b_ahead[i], b_Q[i] - at_p, (b_Q[i] - at_p) - Qo, scen)
                        b_Q[i] = Qo
                if filled:
                    q[i] += 1; cash[i] -= b_px[i]; cost += b_px[i] * lot * c_buy
                    f_i[nf] = i; f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px[i]; nf += 1; b_px[i] = np.nan
                    Dp += dl[i, t]; Vp += vg[i, t]
            if not np.isnan(a_px[i]):
                at_p = 0.0; through = False
                for j in range(tr_start[i, s], tr_start[i, s + 1]):
                    if abs(tr_px[j] - a_px[i]) < tick * 0.01:
                        at_p += tr_vol[j]
                    elif tr_px[j] > a_px[i] + 1e-9:
                        through = True
                filled = through or (not np.isnan(bb[i, s]) and bb[i, s] >= a_px[i] - 1e-9)
                if not filled:
                    filled = at_p > a_ahead[i]
                    if not filled:
                        a_ahead[i] -= at_p
                        Qo = level_qty(apx[i, :, s], aqt[i, :, s], a_px[i], False, tick)
                        if Qo == 0.0 and not np.isnan(ba[i, s]) and a_px[i] < ba[i, s] - 1e-9:
                            a_ahead[i] = 0.0
                        elif Qo >= 0 and a_Q[i] >= 0:
                            a_ahead[i] = _cancel(a_ahead[i], a_Q[i] - at_p, (a_Q[i] - at_p) - Qo, scen)
                        a_Q[i] = Qo
                if filled:
                    q[i] -= 1; cash[i] += a_px[i]; cost += a_px[i] * lot * c_sell
                    f_i[nf] = i; f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px[i]; nf += 1; a_px[i] = np.nan
                    Dp -= dl[i, t]; Vp -= vg[i, t]
    return (f_i[:nf], f_t[:nf], f_side[:nf], f_px[:nf], f_fl[:nf], q, cash, cost,
            ev_t[:ne], ev_c[:ne], ev_v[:ne], used_day, halt_t, dead_s, over_cancels)


def cost_rates(r=RATES):
    """Rs cost per Rs of premium for a buy and a sell fill ('member' scheme: no brokerage) - same as costs.py."""
    reg = r["exchange_txn"] + (r["sebi_per_crore"] + r["ipft_per_crore"]) / 1e7
    c_buy = r["stamp_buy"] + reg * (1 + r["gst"])
    c_sell = r["stt_sell"] + reg * (1 + r["gst"])
    return c_buy, c_sell


def verify_log(path):
    """Re-check the whole hash chain; returns (ok, number of events, last hash)."""
    if not os.path.exists(path):
        return True, 0, "GENESIS"
    with open(path, encoding="utf-8") as f:
        lines = f.read().strip().splitlines()[1:]
    prev = "GENESIS"
    for k, line in enumerate(lines):
        if line.rsplit(",", 1)[-1] != prev:
            return False, k, prev
        prev = hashlib.sha256(line.encode()).hexdigest()
    return True, len(lines), prev


def append_log(path, rows, run_id):
    """Append-only, hash-chained event log: each line stores sha256(previous line). The chain is verified first;
    a broken chain stops the run (tamper-evident; someone rewriting the WHOLE file could recompute it)."""
    ok, nseq, prev = verify_log(path)
    assert ok, f"event log hash chain broken at line {nseq + 2} - file was edited"
    new = not os.path.exists(path)
    with open(path, "a", encoding="utf-8", newline="") as f:
        if new:
            f.write("seq,run_id,time,inst,config,event,value,prev_sha256\n")
        for r in rows:
            line = f"{nseq},{run_id},{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{prev}"
            f.write(line + "\n")
            prev = hashlib.sha256(line.encode()).hexdigest(); nseq += 1


def main():
    t0 = time.time()
    E = pd.read_csv(os.path.join(REPORTS, "risk_exposure.csv"))
    ref = E.groupby("inst")[["max_delta_units", "max_vega_1pt"]].median()
    Rl = pd.read_csv(os.path.join(REPORTS, "risk_limits_daily.csv"))
    base_loss = Rl[Rl["config"] == "delta 30% + vega 30%"].groupby("inst")["net_pnl"].median()
    for inst in INST:
        assert inst in ref.index and inst in base_loss.index, f"run risk_exposure.py and risk.py first ({inst})"
    c_buy, c_sell = cost_rates()
    log_path = os.path.join(REPORTS, "event_log.csv")
    run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}"
    rows = []; nchk = 0
    for inst, sub in INST.items():
        lot = LOT[inst]
        Ld = RISK_D * ref.loc[inst, "max_delta_units"]; Lv = RISK_V * ref.loc[inst, "max_vega_1pt"]
        assert np.isfinite(base_loss[inst]) and base_loss[inst] < 0, \
            f"median base day for {inst} is not a loss ({base_loss[inst]:.0f}) - loss-limit rule needs redefining"
        loss_lim = LOSS_X * abs(base_loss[inst])
        tm = pd.read_parquet(os.path.join(BASE, sub, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
            ivp = os.path.join(BASE, "iv", inst, f"date={ds}", "iv.parquet")
            if ds > DEV_LAST_DAY or (inst, ds) in EXCLUDE or not os.path.exists(feat) or not os.path.exists(ivp):
                continue
            opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
            if opts.empty:
                continue
            grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
            n = len(grid)
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
            Fg = dict(tuple(pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed"]).groupby("token")))
            toks = [t for t, a in per.items() if t in Fg and np.isfinite(a["mid"]).any()]
            if not toks:
                continue
            S = stack_day(per, toks, n); m = len(toks)
            pb = np.zeros((m, n), np.bool_); pa = np.zeros((m, n), np.bool_); wd = np.zeros((m, n), np.int64)
            for i, tok in enumerate(toks):
                g = Fg[tok].set_index("t")
                lag0 = np.nan_to_num(g["stale_lag"].reindex(range(n)).values * lot, nan=0.0)
                ps0 = np.nan_to_num(g["p_stressed"].reindex(range(n)).values, nan=0.0)
                pb[i] = lag0 <= -STALE_RS; pa[i] = lag0 >= STALE_RS
                wd[i] = np.where(ps0 >= STRESS_P, STRESS_W, 0)
            dl, vg, known = second_greeks(ivp, toks, grid, lot)
            marks = np.array([per[t]["mid"][np.flatnonzero(np.isfinite(per[t]["mid"]))[-1]] for t in toks])
            base = (S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"],
                    S["tr_px"], S["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S, pb, pa, wd, SCEN_PROP, dl, vg, known)
            big = 10 ** 12
            for name, use_loss, use_dm, use_rate in CONFIGS:
                r = run_ctl(*base, Ld, Lv, float(lot), c_buy, c_sell,
                            loss_lim if use_loss else np.inf, DM_FRAC if use_dm else 0.0,
                            *(KITE if use_rate else (big, big, big)))
                fi, ft, fs, fp, ffl, q, cash, cst, et, ec, evv, used, halt_t, dead_s, ovc = r
                if name.startswith("base"):            # all brakes off == risk.run_port, fill for fill
                    x = run_port(*base, Ld, Lv)
                    assert np.array_equal(x[0], fi) and np.array_equal(x[1], ft) and np.array_equal(x[2], fs) \
                        and np.allclose(x[3], fp) and np.array_equal(x[4], q) and np.allclose(x[5], cash), \
                        f"run_ctl != run_port {inst} {ds}"
                    nchk += 1
                fc = fill_costs(fp, fs, lot, "member")["total"].sum() if len(ft) else 0.0
                assert np.isclose(fc, cst, rtol=1e-9, atol=1e-6), f"running cost {cst} != fill_costs {fc}"   # one cost model
                net = float(((cash + q * marks) * lot).sum() - fc)
                rows.append({"inst": inst, "date": ds, "config": name, "net_pnl": net, "fills": len(ft),
                             "flatten_fills": int(ffl.sum()), "order_actions": int(used),
                             "halted": halt_t >= 0, "residual_lots": int(np.abs(q).sum()) if halt_t >= 0 else 0,
                             "over_budget_cancels": int(ovc),
                             "halt_time": str(grid[halt_t].time()) if halt_t >= 0 else "",
                             "feed_dead_s": int(dead_s), "events": len(et)})
                append_log(log_path, [(grid[min(int(a), n - 1)].isoformat(), inst, name, EV[int(c)], f"{v:.0f}")
                                      for a, c, v in zip(et, ec, evv)], run_id)
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    if not rows:
        raise SystemExit("no development days found")
    R = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    R.to_csv(os.path.join(REPORTS, "controls_daily.csv"), index=False)
    out = []
    print(f"\nOPS CONTROLS ON FROZEN D + RISK LAYER (development days; net Rs/day after costs)")
    print(f"loss limit = {LOSS_X} x median base daily loss; dead-man if < {DM_FRAC:.0%} of options fresh; "
          f"Kite limits {KITE[0]}/s, {KITE[1]}/min, {KITE[2]}/day")
    print(f"{'inst':9s} {'config':28s} {'net/day':>12s} {'vs base':>11s} {'halt days':>9s} {'fills/day':>10s} "
          f"{'actions/day':>11s} {'dead s/day':>10s}")
    for inst, g in R.groupby("inst", sort=False):
        P = g.pivot(index="date", columns="config", values="net_pnl")
        for name, *_ in CONFIGS:
            h = g[g["config"] == name]
            out.append({"inst": inst, "config": name, "net_per_day": h["net_pnl"].mean(),
                        "diff_vs_base": (P[name] - P[CONFIGS[0][0]]).mean(), "halt_days": int(h["halted"].sum()),
                        "days": len(h), "fills_per_day": h["fills"].mean(), "actions_per_day": h["order_actions"].mean(),
                        "dead_s_per_day": h["feed_dead_s"].mean()})
            o = out[-1]
            print(f"{inst:9s} {name:28s} {o['net_per_day']:+12.0f} {o['diff_vs_base']:+11.0f} "
                  f"{o['halt_days']:4d}/{o['days']:<4d} {o['fills_per_day']:10.0f} {o['actions_per_day']:11.0f} "
                  f"{o['dead_s_per_day']:10.0f}")
    pd.DataFrame(out).to_csv(os.path.join(REPORTS, "controls.csv"), index=False)
    print(f"\nengine check passed on {nchk} days: all brakes off == risk.run_port fill for fill.")
    print("actions/day in the base row = order actions the strategy WANTS; compare with Kite's 5,000/day.")
    ok, nev, last = verify_log(log_path)
    print(f"Event log {log_path}: {nev:,} events, hash chain {'OK' if ok else 'BROKEN'}, final hash {last[:16]}...")
    print(f"halt days with positions left open (no price to flatten): {int((R['residual_lots'] > 0).sum())}; "
          f"cancels sent beyond Kite budget (emergency priority): {int(R['over_budget_cancels'].sum()):,}")
    print("Marks: last valid mid of each option (may be stale if its book vanished) - stated limitation.")
    print("Saved", os.path.join(REPORTS, "controls.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
