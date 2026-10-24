"""SENTINEL live shadow - the quoting engine, one second at a time (pure Python, no numba).

This is controls.run_ctl rewritten as a step function so it can run on a LIVE feed: every second the runner
hands it the book at second t (decide quotes) and the trades + book of second s = t+1 (did our quotes fill?).
Fed the same arrays, it must produce exactly the same fills as the backtest engine - test_live_engine.py checks
that fill for fill. Nothing here sends orders: it is a shadow (would-be quotes, would-be fills).

Per option each second (frozen strategy D + frozen risk layer R + ops brakes):
  quote at the touch (widened by D's stress rule), pull the stale side (D), block quotes that would push portfolio
  |delta| / |vega| past the limits (R), halt + flatten below the daily loss limit, pull everything when the feed is
  dead, count every order action (place / modify / cancel) against Kite's 10/s, 400/min, 5000/day.
"""
import math
import numpy as np

EPS = 1e-9


def level_qty(px, qty, P, is_bid, tick):
    """Others' quantity at price P (copy of queue_model.level_qty). -1 = deeper than the visible levels."""
    best = px[0]
    if math.isnan(best):
        return -1.0
    if (is_bid and P > best + EPS) or ((not is_bid) and P < best - EPS):
        return 0.0
    for i in range(len(px)):
        if not math.isnan(px[i]) and abs(px[i] - P) < tick * 0.01:
            return float(qty[i])
    last = -1
    for i in range(len(px)):
        if not math.isnan(px[i]):
            last = i
    if last >= 0 and ((is_bid and P < px[last] - EPS) or ((not is_bid) and P > px[last] + EPS)):
        return -1.0
    return 0.0


def cancel_adj(ahead, exp_q, canc, scen):
    """Queue position after others cancel (copy of robustness_d._cancel). scen 1 = proportional."""
    if canc > 0 and exp_q > 0:
        if scen == 0:
            ahead -= canc
        elif scen == 1:
            ahead -= canc * min(ahead, exp_q) / exp_q
        else:
            behind = max(exp_q - ahead, 0.0)
            ahead -= max(canc - behind, 0.0)
    return max(ahead, 0.0)


def breach(x, dx, lim):
    y = x + dx
    return abs(y) > lim and abs(y) > abs(x)


class Engine:
    """State for m options. Prices per option unit; lot converts to Rs."""

    def __init__(self, m, lot, tick, qmax, max_age, flat_from, lim_d, lim_v, c_buy, c_sell,
                 loss_lim=math.inf, dm_frac=0.0, r_sec=10 ** 12, r_min=10 ** 12, r_day=10 ** 12, scen=1):
        self.m, self.lot, self.tick, self.qmax, self.max_age, self.flat_from = m, lot, tick, qmax, max_age, flat_from
        self.lim_d, self.lim_v, self.c_buy, self.c_sell = lim_d, lim_v, c_buy, c_sell
        self.loss_lim, self.dm_frac, self.r_sec, self.r_min, self.r_day, self.scen = loss_lim, dm_frac, r_sec, r_min, r_day, scen
        nan = float("nan")
        self.q = [0] * m; self.cash = [0.0] * m; self.cost = 0.0
        self.b_px = [nan] * m; self.b_ahead = [0.0] * m; self.b_Q = [0.0] * m
        self.a_px = [nan] * m; self.a_ahead = [0.0] * m; self.a_Q = [0.0] * m
        self.last_mid = [nan] * m; self.noprice_logged = [False] * m
        self.halted = False; self.halt_t = -1; self.dead = False; self.dead_s = 0
        self.used_day = 0; self.used_min = 0; self.cur_min = -1; self.over_cancels = 0
        self.day_flag = False; self.min_flag = -1; self.sec_flag_min = -1
        self.fills = []      # (option, s, side, price, is_flatten)
        self.events = []     # (t, code, value)

    def _ev(self, t, code, v):
        self.events.append((t, code, v))

    def step(self, t, mid, bb, ba, age, bpx, bqt, apx, aqt, pull_b, pull_a, widen, dl, vg, known,
             bb_s, ba_s, age_s, bpx_s, bqt_s, apx_s, aqt_s, trades_s):
        """mid/bb/ba/age/pull/widen/dl/vg/known: per-option values at second t; bpx..aqt: per-option level lists at t.
        *_s: the same at s = t+1; trades_s[i] = list of (price, volume) printed in second s for option i."""
        m, lot, tick = self.m, self.lot, self.tick
        q, cash = self.q, self.cash
        Dp = 0.0; Vp = 0.0; mtm = 0.0; nfresh = 0
        for i in range(m):
            Dp += q[i] * dl[i]; Vp += q[i] * vg[i]
            if not math.isnan(mid[i]):
                self.last_mid[i] = mid[i]
            mtm += cash[i] * lot
            if q[i] != 0 and not math.isnan(self.last_mid[i]):
                mtm += q[i] * self.last_mid[i] * lot
            if (math.isfinite(mid[i]) and math.isfinite(bb[i]) and math.isfinite(ba[i]) and bb[i] > 0 and ba[i] > bb[i]
                    and math.isfinite(age[i]) and age[i] <= self.max_age):
                nfresh += 1
        pnl = mtm - self.cost
        s = t + 1
        # brakes 1+2: loss limit -> halt -> flatten (retried each second while a position has no valid price)
        if not self.halted and pnl < -self.loss_lim:
            self.halted = True; self.halt_t = t; self._ev(t, 1, pnl)
        if self.halted:
            for i in range(m):
                self.b_px[i] = float("nan"); self.a_px[i] = float("nan")
                if q[i] == 0:
                    continue
                px = bb_s[i] if q[i] > 0 else ba_s[i]
                okbook = (math.isfinite(bb_s[i]) and math.isfinite(ba_s[i]) and bb_s[i] > 0 and ba_s[i] > bb_s[i]
                          and math.isfinite(age_s[i]) and age_s[i] <= self.max_age)
                if not okbook or not math.isfinite(px) or px <= 0:
                    if not self.noprice_logged[i]:
                        self.noprice_logged[i] = True; self._ev(s, 3, i)
                    continue
                side = -1 if q[i] > 0 else 1
                for _ in range(abs(q[i])):
                    self.fills.append((i, s, side, px, True))
                    cash[i] -= side * px
                    self.cost += px * lot * (self.c_buy if side > 0 else self.c_sell)
                q[i] = 0
                self._ev(s, 2, i)
            return
        # brake 3: whole-feed dead-man
        feed_dead = self.dm_frac > 0 and nfresh < self.dm_frac * m
        if feed_dead != self.dead:
            self._ev(t, 4 if feed_dead else 5, nfresh); self.dead = feed_dead
        if self.dead:
            self.dead_s += 1
        mn = t // 60
        if mn != self.cur_min:
            self.cur_min = mn; self.used_min = 0
        used_sec = 0
        for i in range(m):
            live = not (math.isnan(mid[i]) or math.isnan(bb[i]) or math.isnan(ba[i]) or age[i] > self.max_age)
            want_b = float("nan"); want_a = float("nan")
            if live and not self.dead:
                k = widen[i]
                bid = math.floor((bb[i] - k * tick) / tick + 1e-9) * tick
                ask = math.ceil((ba[i] + k * tick) / tick - 1e-9) * tick
                if bid > ba[i] - tick:
                    bid = ba[i] - tick
                if ask < bb[i] + tick:
                    ask = bb[i] + tick
                qb = q[i] < self.qmax; qa = q[i] > -self.qmax
                if t >= self.flat_from:
                    qb = q[i] < 0; qa = q[i] > 0
                if qb and bid > 0 and not pull_b[i]:
                    want_b = bid
                if qa and not pull_a[i]:
                    want_a = ask
            if not math.isnan(want_b) and (breach(Dp, dl[i], self.lim_d) or breach(Vp, vg[i], self.lim_v)):
                want_b = float("nan")
            if not math.isnan(want_a) and (breach(Dp, -dl[i], self.lim_d) or breach(Vp, -vg[i], self.lim_v)):
                want_a = float("nan")
            if not known[i] and (self.lim_d < math.inf or self.lim_v < math.inf):
                if not math.isnan(want_b) and q[i] >= 0:
                    want_b = float("nan")
                if not math.isnan(want_a) and q[i] <= 0:
                    want_a = float("nan")
            for side in (1, -1):
                want = want_b if side == 1 else want_a
                cur = self.b_px[i] if side == 1 else self.a_px[i]
                act = (math.isnan(want) and not math.isnan(cur)) or \
                      (not math.isnan(want) and (math.isnan(cur) or abs(want - cur) > tick * 0.01))
                if not act:
                    continue
                if math.isnan(want):                          # cancel: emergency priority, always allowed, counted
                    used_sec += 1; self.used_min += 1; self.used_day += 1
                    if used_sec > self.r_sec or self.used_min > self.r_min or self.used_day > self.r_day:
                        self.over_cancels += 1
                    if side == 1:
                        self.b_px[i] = float("nan")
                    else:
                        self.a_px[i] = float("nan")
                elif used_sec < self.r_sec and self.used_min < self.r_min and self.used_day < self.r_day:
                    used_sec += 1; self.used_min += 1; self.used_day += 1
                    if side == 1:
                        self.b_px[i] = want; Q = level_qty(bpx[i], bqt[i], want, True, tick)
                        self.b_ahead[i] = 1e18 if Q < 0 else Q; self.b_Q[i] = Q
                    else:
                        self.a_px[i] = want; Q = level_qty(apx[i], aqt[i], want, False, tick)
                        self.a_ahead[i] = 1e18 if Q < 0 else Q; self.a_Q[i] = Q
                else:
                    if self.used_day >= self.r_day and not self.day_flag:
                        self.day_flag = True; self._ev(t, 8, self.used_day)
                    elif self.used_min >= self.r_min and self.min_flag != mn:
                        self.min_flag = mn; self._ev(t, 7, self.used_min)
                    elif used_sec >= self.r_sec and self.sec_flag_min != mn:
                        self.sec_flag_min = mn; self._ev(t, 6, used_sec)
            # fills during second s (identical to the backtest engines)
            if not math.isnan(self.b_px[i]):
                P = self.b_px[i]; at_p = 0.0; through = False
                for px, vol in trades_s[i]:
                    if abs(px - P) < tick * 0.01:
                        at_p += vol
                    elif px < P - EPS:
                        through = True
                filled = through or (not math.isnan(ba_s[i]) and ba_s[i] <= P + EPS)
                if not filled:
                    filled = at_p > self.b_ahead[i]
                    if not filled:
                        self.b_ahead[i] -= at_p
                        Qo = level_qty(bpx_s[i], bqt_s[i], P, True, tick)
                        if Qo == 0.0 and not math.isnan(bb_s[i]) and P > bb_s[i] + EPS:
                            self.b_ahead[i] = 0.0
                        elif Qo >= 0 and self.b_Q[i] >= 0:
                            self.b_ahead[i] = cancel_adj(self.b_ahead[i], self.b_Q[i] - at_p, (self.b_Q[i] - at_p) - Qo, self.scen)
                        self.b_Q[i] = Qo
                if filled:
                    q[i] += 1; cash[i] -= P; self.cost += P * lot * self.c_buy
                    self.fills.append((i, s, 1, P, False)); self.b_px[i] = float("nan")
                    Dp += dl[i]; Vp += vg[i]
            if not math.isnan(self.a_px[i]):
                P = self.a_px[i]; at_p = 0.0; through = False
                for px, vol in trades_s[i]:
                    if abs(px - P) < tick * 0.01:
                        at_p += vol
                    elif px > P + EPS:
                        through = True
                filled = through or (not math.isnan(bb_s[i]) and bb_s[i] >= P - EPS)
                if not filled:
                    filled = at_p > self.a_ahead[i]
                    if not filled:
                        self.a_ahead[i] -= at_p
                        Qo = level_qty(apx_s[i], aqt_s[i], P, False, tick)
                        if Qo == 0.0 and not math.isnan(ba_s[i]) and P < ba_s[i] - EPS:
                            self.a_ahead[i] = 0.0
                        elif Qo >= 0 and self.a_Q[i] >= 0:
                            self.a_ahead[i] = cancel_adj(self.a_ahead[i], self.a_Q[i] - at_p, (self.a_Q[i] - at_p) - Qo, self.scen)
                        self.a_Q[i] = Qo
                if filled:
                    q[i] -= 1; cash[i] += P; self.cost += P * lot * self.c_sell
                    self.fills.append((i, s, -1, P, False)); self.a_px[i] = float("nan")
                    Dp -= dl[i]; Vp -= vg[i]

    def pnl(self, marks):
        """Net Rs: cash + inventory at marks - costs."""
        return sum((self.cash[i] + self.q[i] * marks[i]) * self.lot for i in range(self.m)) - self.cost


def run_arrays(eng, S, pb, pa, wd, dl, vg, known):
    """Drive the engine over pre-built day arrays (same layout as risk.stack_day) - used by the tests and by the
    offline replay mode of shadow_live.py."""
    m, n = S["mid"].shape
    ts = S["tr_start"]; tp = S["tr_px"]; tv = S["tr_vol"]
    for t in range(n - 1):
        s = t + 1
        trades_s = [list(zip(tp[ts[i, s]:ts[i, s + 1]], tv[ts[i, s]:ts[i, s + 1]])) for i in range(m)]
        eng.step(t, S["mid"][:, t], S["bb"][:, t], S["ba"][:, t], S["age"][:, t],
                 S["bpx"][:, :, t], S["bqt"][:, :, t], S["apx"][:, :, t], S["aqt"][:, :, t],
                 pb[:, t], pa[:, t], wd[:, t], dl[:, t], vg[:, t], known[:, t],
                 S["bb"][:, s], S["ba"][:, s], S["age"][:, s],
                 S["bpx"][:, :, s], S["bqt"][:, :, s], S["apx"][:, :, s], S["aqt"][:, :, s], trades_s)
    return eng
