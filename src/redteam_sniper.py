"""SENTINEL red team, step 2: build the sniper and set his dials on CALIBRATION days only.

The sniper (fake informed trader):
  - sees the mid H = 1 s into the future (same horizon as the markout; Oct 15: ~all the loss is there by 1 s)
  - hits our BID when the future mid is more than c ticks BELOW our bid  (we buy, price then falls)
    lifts our ASK when the future mid is more than c ticks ABOVE our ask (we sell, price then rises)
  - at most k hits per option per minute (so he cannot take every second)
  - he trades BEFORE the normal market in that second; a hit quote is gone and is re-quoted next second.
With k = 0 the engine must equal robustness_d.run_ds fill for fill (checked on every option).

Calibration objective (stated explicitly): with the sniper switched on, the WHOLE calibration period should look
like the worst 10% of real windows did without him - "every window as bad as the worst real windows".
  target_markout : attacked T0's pooled +1 s markout per fill (all calibration fills) = worst-window markout
  target_rate    : attacked T0's fills per fresh-book option-minute = worst-window rate
Same cohort as step 1 (shared valid_fresh): fills before the 15:10 flatten inside full 15-min windows, with a valid
+1 s markout (valid, non-crossed, fresh book at t-1 and t+1); exposure = valid fresh-book option-seconds before 15:10. Residuals of BOTH targets are reported.
This is a FUTURE-INFORMED attacker (perfect 1 s foresight, rate-capped): a stress model, not a reconstruction
of real informed traders.
Data use: only calibration days are replayed. The main sniper uses calibration targets only. The STRESS sniper
picks, from the same calibration-day grid, the dials closest to the CHECK-part targets (read from
redteam_target.csv): a post-hoc construction added after seeing October got worse, not a check-period
calibration. Strategies are never changed. Test days (from Oct 16) are not read.
Output: E:\\sentinel\\reports\\redteam_grid.csv (every grid point), redteam_sniper.csv (chosen dials)
"""
import os, time
import numpy as np
import pandas as pd
from numba import njit
from replay import BASE, REPORTS, INST, LOT, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays, level_qty
from robustness_d import run_ds, _cancel
from redteam_target import dev_days, H, SCEN_PROP, valid_fresh

C_GRID = (0, 1, 2, 3, 5, 8, 12, 20)     # ticks beyond our quote the future mid must be
K_GRID = (1, 2, 3, 5, 8, 12, 20, 30, 45, 60)   # max hits per option per minute (60 = up to one a second)
RATE_TOL = 0.05                         # 'rate-matched' = fill rate within 5% of the target


@njit(cache=True)
def run_snipe(mid, bb, ba, age, bpx, bqt, apx, aqt, tr_start, tr_px, tr_vol, flat_from, qmax, tick, max_age,
              pull_b, pull_a, widen, scen, h, c_ticks, k_per_min):
    """run_ds + sniper. Returns fills (time, side, price, is_sniper), final inventory, cash, max |inventory|."""
    n = mid.shape[0]
    f_t = np.empty(n * 2, np.int64); f_side = np.empty(n * 2, np.int64); f_px = np.empty(n * 2, np.float64)
    f_sn = np.zeros(n * 2, np.bool_)
    nf = 0; q = 0; cash = 0.0
    b_px = np.nan; b_ahead = 0.0; b_Q = 0.0
    a_px = np.nan; a_ahead = 0.0; a_Q = 0.0
    used = np.zeros(n // 60 + 2, np.int64)          # sniper hits per minute (this option)
    qmax_seen = 0
    for t in range(n - 1):
        m = mid[t]
        live = not (np.isnan(m) or np.isnan(bb[t]) or np.isnan(ba[t]) or age[t] > max_age)
        want_b = np.nan; want_a = np.nan
        if live:
            k = widen[t]
            bid = np.floor((bb[t] - k * tick) / tick + 1e-9) * tick
            ask = np.ceil((ba[t] + k * tick) / tick - 1e-9) * tick
            if bid > ba[t] - tick:
                bid = ba[t] - tick
            if ask < bb[t] + tick:
                ask = bb[t] + tick
            qb = q < qmax; qa = q > -qmax
            if t >= flat_from:
                qb = q < 0; qa = q > 0
            if qb and bid > 0 and not pull_b[t]:
                want_b = bid
            if qa and not pull_a[t]:
                want_a = ask
        if np.isnan(want_b):
            b_px = np.nan
        elif np.isnan(b_px) or abs(want_b - b_px) > tick * 0.01:
            b_px = want_b; Q = level_qty(bpx[:, t], bqt[:, t], b_px, True, tick)
            b_ahead = 1e18 if Q < 0 else Q; b_Q = Q
        if np.isnan(want_a):
            a_px = np.nan
        elif np.isnan(a_px) or abs(want_a - a_px) > tick * 0.01:
            a_px = want_a; Q = level_qty(apx[:, t], aqt[:, t], a_px, False, tick)
            a_ahead = 1e18 if Q < 0 else Q; a_Q = Q
        s = t + 1
        # ---- sniper: acts first in second s, knows mid[s + h] ----
        if k_per_min > 0 and s + h < n and not np.isnan(mid[s + h]) and age[s + h] <= max_age \
                and bb[s + h] > 0 and ba[s + h] > bb[s + h]:
            mi = s // 60
            fut = mid[s + h]
            if not np.isnan(b_px) and used[mi] < k_per_min and fut < b_px - c_ticks * tick - 1e-9:
                q += 1; cash -= b_px; f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px; f_sn[nf] = True; nf += 1
                b_px = np.nan; used[mi] += 1
                if abs(q) > qmax_seen:
                    qmax_seen = abs(q)
            if not np.isnan(a_px) and used[mi] < k_per_min and fut > a_px + c_ticks * tick + 1e-9:
                q -= 1; cash += a_px; f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px; f_sn[nf] = True; nf += 1
                a_px = np.nan; used[mi] += 1
                if abs(q) > qmax_seen:
                    qmax_seen = abs(q)
        # ---- normal market (identical to run_ds) ----
        if not np.isnan(b_px):
            at_p = 0.0; through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - b_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] < b_px - 1e-9:
                    through = True
            filled = through or (not np.isnan(ba[s]) and ba[s] <= b_px + 1e-9)
            if not filled:
                filled = at_p > b_ahead
                if not filled:
                    b_ahead -= at_p
                    Qo = level_qty(bpx[:, s], bqt[:, s], b_px, True, tick)
                    if Qo == 0.0 and not np.isnan(bb[s]) and b_px > bb[s] + 1e-9:
                        b_ahead = 0.0
                    elif Qo >= 0 and b_Q >= 0:
                        b_ahead = _cancel(b_ahead, b_Q - at_p, (b_Q - at_p) - Qo, scen)
                    b_Q = Qo
            if filled:
                q += 1; cash -= b_px; f_t[nf] = s; f_side[nf] = 1; f_px[nf] = b_px; nf += 1; b_px = np.nan
                if abs(q) > qmax_seen:
                    qmax_seen = abs(q)
        if not np.isnan(a_px):
            at_p = 0.0; through = False
            for j in range(tr_start[s], tr_start[s + 1]):
                if abs(tr_px[j] - a_px) < tick * 0.01:
                    at_p += tr_vol[j]
                elif tr_px[j] > a_px + 1e-9:
                    through = True
            filled = through or (not np.isnan(bb[s]) and bb[s] >= a_px - 1e-9)
            if not filled:
                filled = at_p > a_ahead
                if not filled:
                    a_ahead -= at_p
                    Qo = level_qty(apx[:, s], aqt[:, s], a_px, False, tick)
                    if Qo == 0.0 and not np.isnan(ba[s]) and a_px < ba[s] - 1e-9:
                        a_ahead = 0.0
                    elif Qo >= 0 and a_Q >= 0:
                        a_ahead = _cancel(a_ahead, a_Q - at_p, (a_Q - at_p) - Qo, scen)
                    a_Q = Qo
            if filled:
                q -= 1; cash += a_px; f_t[nf] = s; f_side[nf] = -1; f_px[nf] = a_px; nf += 1; a_px = np.nan
                if abs(q) > qmax_seen:
                    qmax_seen = abs(q)
    return f_t[:nf], f_side[:nf], f_px[:nf], f_sn[:nf], q, cash, qmax_seen


FULL_END = 24 * 900    # step 1 uses the 24 full 15-min windows (09:20-15:20); the short last one is dropped


def fill_stats(a, ft, fs, sn, lot, flat_from):
    """Same cohort as step 1: fills before the flatten, in full windows, with a valid +H s markout; exposure =
    valid fresh-book option-seconds before the flatten. Returns (valid fills, valid sniper fills, summed markout, exposure minutes, executed fills)."""
    mid = a["mid"]; n = len(mid)
    fresh = valid_fresh(a)
    ex = fresh.copy(); ex[flat_from:] = False; ex[FULL_END:] = False
    if len(ft) == 0:
        return 0, 0, 0.0, ex.sum() / 60, 0
    fi = np.minimum(ft + H, n - 1)
    good = (ft >= 1) & (ft + H < n) & (ft < FULL_END) & (ft < flat_from) & fresh[np.maximum(ft - 1, 0)] & fresh[fi]
    m = (mid[fi] - mid[ft - 1]) * fs * lot
    return int(good.sum()), int((good & sn).sum()), float(m[good].sum()), ex.sum() / 60, len(ft)


def load_targets():
    T = pd.read_csv(os.path.join(REPORTS, "redteam_target.csv"))
    T = T[T["status"] == "ok"]
    return {(r.inst, r.part): (r.target_markout, r.target_rate) for r in T.itertuples()}


def main():
    t0 = time.time()
    targets = load_targets()
    W = pd.read_csv(os.path.join(REPORTS, "redteam_windows.csv"))
    cal_days = set(zip(W.loc[W["part"] == "calibration", "inst"], W.loc[W["part"] == "calibration", "date"].astype(str)))
    grid = [(c, k) for c in C_GRID for k in K_GRID]
    acc = {}                 # (inst, c, k) -> [fills, markout_sum, sniper_fills]
    expo = {}                # inst -> fresh-book option-minutes
    nchk = 0
    for inst, sub in INST.items():
        lot = LOT[inst]
        tm = pd.read_parquet(os.path.join(BASE, sub, "token_map.parquet"))
        tm["date"] = tm["date"].astype(str).str[:10]
        for ins, ds, d in [x for x in dev_days() if x[0] == inst and (x[0], x[1]) in cal_days]:
            opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
            if opts.empty:
                continue
            gr, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
            n = len(gr)
            flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - gr[0]).total_seconds())
            z = np.zeros(n, np.bool_); w0 = np.zeros(n, np.int64)
            for tok, a in per.items():
                if not np.isfinite(a["mid"]).any():
                    continue
                args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                        a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S, z, z, w0, SCEN_PROP)
                # equivalence: no sniper == robustness_d.run_ds, fill for fill
                ft0, fs0, fp0, q0, c0 = run_ds(*args)
                x = run_snipe(*args, H, 0, 0)
                assert x[6] <= QMAX, f"inventory limit broken (no sniper) {inst} {ds} {tok}"
                assert np.array_equal(x[0], ft0) and np.array_equal(x[1], fs0) and np.allclose(x[2], fp0), \
                    f"run_snipe(k=0) != run_ds on {inst} {ds} {tok}"
                nchk += 1
                _, _, _, ex, _ = fill_stats(a, ft0, fs0, np.zeros(len(ft0), np.bool_), lot, flat_from)
                expo[inst] = expo.get(inst, 0.0) + ex
                for c, k in grid:
                    ft, fs, fp, sn, q, cash, qm = run_snipe(*args, H, c, k)
                    assert qm <= QMAX, f"inventory limit broken (c={c}, k={k}) {inst} {ds} {tok}"
                    nv, nsv, msum, _, nex = fill_stats(a, ft, fs, sn, lot, flat_from)
                    A = acc.setdefault((inst, c, k), [0, 0.0, 0, 0, 0])
                    A[0] += nv; A[1] += msum; A[2] += nsv; A[3] += nex; A[4] += int(sn.sum())
            print(f"{inst:9s} {ds}  ({time.time() - t0:4.0f}s)")
    rows = []
    for (inst, c, k), (nv, msum, nsv, nex, nsx) in acc.items():
        rows.append({"inst": inst, "c_ticks": c, "k_per_min": k, "fills_executed": nex, "sniper_fills_executed": nsx,
                     "fills_valid": nv, "sniper_fills_valid": nsv,
                     "markout_per_fill": msum / max(nv, 1), "rate": nv / max(expo[inst], 1e-9)})
    G = pd.DataFrame(rows)
    os.makedirs(REPORTS, exist_ok=True)
    G.to_csv(os.path.join(REPORTS, "redteam_grid.csv"), index=False)
    # Run 1 showed no (c, k) matches BOTH targets: at a realistic fill rate the sniper cannot reach the tail
    # markout. So two snipers bracket the attack (like the three queue scenarios bracket the queue):
    #   RATE-MATCHED   : fill rate within RATE_TOL of target; among those, the most damaging (c, k)
    #                    = strongest attacker that trades no more often than real worst windows
    #   DAMAGE-MATCHED : the lowest-intensity (c, k) whose markout reaches the target (fewest extra trades)
    #                    = attacker as damaging as the worst windows, whatever rate that needs; if no grid point
    #                      reaches it, the most damaging point is used and flagged NOT REACHED
    chosen = []
    print(f"\nCHOSEN SNIPERS (h = {H} s)")
    print(f"{'inst':9s} {'target':14s} {'sniper':15s} {'c':>3s} {'k':>3s} {'mk/fill':>8s} {'target':>8s} "
          f"{'rate':>7s} {'target':>7s} {'sniper share':>12s}  note")
    for inst in INST:
        g = G[G["inst"] == inst]
        for tlabel, part in (("main", "calibration"), ("STRESS-posthoc", "check")):
            tg = targets.get((inst, part))
            if tg is None or g.empty or not (tg[0] < 0 and tg[1] > 0):
                print(f"{inst:9s} {tlabel:14s} UNAVAILABLE (no valid target: {tg})")
                chosen.append({"inst": inst, "target": part, "status": "unavailable"})
                continue
            tmk, trate = tg
            picks = []
            near = g[(g["rate"] / trate - 1).abs() <= RATE_TOL]
            if len(near):
                picks.append(("rate-matched", near.loc[near["markout_per_fill"].idxmin()], "ok"))
            else:
                picks.append(("rate-matched", g.loc[(g["rate"] / trate - 1).abs().idxmin()], "NO RATE MATCH"))
            reach = g[g["markout_per_fill"] <= tmk]
            if len(reach):
                picks.append(("damage-matched", reach.loc[reach["fills_valid"].idxmin()], "ok"))
            else:
                picks.append(("damage-matched", g.loc[g["markout_per_fill"].idxmin()], "NOT REACHED (max damage)"))
            for slabel, r, note in picks:
                share = r.sniper_fills_valid / max(r.fills_valid, 1)
                chosen.append({"inst": inst, "target": part, "sniper": slabel, "status": note, "h_s": H,
                               "c_ticks": int(r.c_ticks), "k_per_min": int(r.k_per_min),
                               "markout_per_fill": r.markout_per_fill, "target_markout": tmk, "rate": r.rate,
                               "target_rate": trate, "sniper_share_valid": share})
                print(f"{inst:9s} {tlabel:14s} {slabel:15s} {int(r.c_ticks):3d} {int(r.k_per_min):3d} "
                      f"{r.markout_per_fill:+8.2f} {tmk:+8.2f} {r.rate:7.2f} {trate:7.2f} {share:12.1%}  {note}")
    pd.DataFrame(chosen).to_csv(os.path.join(REPORTS, "redteam_sniper.csv"), index=False)
    print(f"\nengine check passed on {nchk:,} option-days: run_snipe with no sniper equals run_ds fill for fill;")
    print(f"inventory never exceeded QMAX={QMAX} in any grid run.")
    print("Dials set on calibration days only. The STRESS sniper uses the check-part target and is labelled post-hoc.")
    print("rate-matched = realistic intensity; damage-matched = tail-level damage at whatever intensity it takes.")
    print("Step 3 tests every strategy against BOTH; a strategy is robust only if it holds against both.")
    print("Saved", os.path.join(REPORTS, "redteam_sniper.csv"), f"({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
