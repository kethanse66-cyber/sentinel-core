"""SENTINEL live shadow mode - frozen strategy D + frozen risk layer + ops brakes, quoting the LIVE Kite feed.

No orders are ever sent. Every second the shadow decides the quotes it WOULD show, and the next second's live
trades and book decide whether they WOULD have filled (same queue model as the backtest). Fills, brakes and a
hash-chained event log are written as the day runs; a report is written at 15:25.

The book is rebuilt from ticks exactly as the backtest loader builds it (queue_model.day_arrays): per second, the
last valid value of each of the 5 levels, carried forward; book age = seconds since the last valid update; trades
= increases in volume_traded at the tick's last price, stamped with the arrival second. Signals: live_features.py.
Quoting: live_engine.Engine (== controls.run_ctl, see test_live_engine.py).
Brakes in shadow: loss limit + flatten and dead-man ON; Kite order limits COUNTED, not enforced (the strategy is
known to need ~830k actions/day vs 5,000 allowed - enforcing would stop it in the first minutes; the count is
reported every minute and in the daily report).

Usage on EC2 (after the loggers are running and logged in, before 09:15) - ONE process, ONE WebSocket, both
instruments (Kite allows 3 WebSockets per API key; the two loggers use 2):
    ~/run_shadow.sh
Offline check (PC or EC2): replay a logged day through the SAME code, then compare with the backtest:
    python shadow_live.py --inst nifty --offline C:\\quant-data\\sentinel\\clean\\date=2026-10-15 --tokenmap C:\\quant-data\\sentinel\\clean\\token_map.parquet
Output: shadow_out/<inst>/<date>/ fills.csv, minutes.csv, events.csv, report.json, mids.npz
"""
import argparse, datetime as dt, hashlib, json, math, os, queue, sys, time
import numpy as np
from live_engine import Engine
from live_features import LiveFeatures, R, YEAR_S, SNAP_FRESH_S

L = 5
GREEK_MAX_AGE_S = 300            # risk-layer Greeks: a computed value is held at most 300 s (risk.second_greeks)
EV = {1: "HALT_LOSS_LIMIT", 2: "FLATTEN", 3: "FLATTEN_NO_PRICE", 4: "FEED_DEAD_ON", 5: "FEED_DEAD_OFF",
      6: "RATE_SECOND_LIMIT", 7: "RATE_MINUTE_LIMIT", 8: "RATE_DAY_EXHAUSTED", 9: "SHADOW_START", 10: "SHADOW_END"}


def ist_now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).replace(tzinfo=None).isoformat(timespec="seconds")


def sod(hms):
    h, m, s = (int(x) for x in hms.split(":"))
    return h * 3600 + m * 60 + s


def ncdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


class EventLog:
    """Append-only, hash-chained CSV (same scheme as controls.py)."""

    def __init__(self, path, run_id):
        self.path, self.run_id = path, run_id
        self.prev, self.seq = "GENESIS", 0
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                lines = f.read().strip().splitlines()[1:]
            for line in lines:
                assert line.rsplit(",", 1)[-1] == self.prev, f"event log hash chain broken at seq {self.seq}"
                self.prev = hashlib.sha256(line.encode()).hexdigest(); self.seq += 1
        else:
            with open(path, "w", encoding="utf-8") as f:
                f.write("seq,run_id,time,event,value,prev_sha256\n")

    def add(self, when, code, value):
        line = f"{self.seq},{self.run_id},{when},{EV.get(code, code)},{value},{self.prev}"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        self.prev = hashlib.sha256(line.encode()).hexdigest(); self.seq += 1


class Shadow:
    def __init__(self, inst, day, instruments, P, out_dir, run_id):
        c = P["constants"]; ic = P["instruments"][inst]
        self.inst, self.day, self.ins = inst, day, instruments
        self.m = len(instruments); self.tok = [int(x["instrument_token"]) for x in instruments]
        self.idx = {t: i for i, t in enumerate(self.tok)}; self.spot_tok = int(ic["spot_token"])
        src = (ic.get("hmm") or {}).get("source", inst)          # regime index: own, or NIFTY's (as regime_hmm.py)
        self.hmm_tok = int(P["instruments"][src]["spot_token"]) if (src != inst and src in P["instruments"]) else None
        self.S_hmm = np.nan
        self.lot = float(ic["lot"]); self.tick = float(c["tick"]); self.max_age = float(c["max_quote_age_s"])
        self.g0, self.gend = sod(c["grid_start"]), sod(c["grid_end"]); self.n = self.gend - self.g0 + 1
        flat_from = sod(c["flatten_from"]) - self.g0
        self.eng = Engine(self.m, self.lot, self.tick, int(c["qmax"]), self.max_age, flat_from,
                          ic["lim_delta"], ic["lim_vega"], c["c_buy"], c["c_sell"], ic["loss_limit"], c["dm_frac"],
                          10 ** 12, 10 ** 12, 10 ** 12, int(c["scen"]))
        self.feat = LiveFeatures(instruments, self.lot, ic["hmm"], day)
        self.K = np.array([float(x["strike"]) for x in instruments]); self.call = np.array([x["instrument_type"] == "CE" for x in instruments])
        self.exp_s = self.feat.exp_s
        nan = np.nan; m = self.m
        self.bpx = np.full((m, L), nan); self.bqt = np.full((m, L), nan); self.apx = np.full((m, L), nan); self.aqt = np.full((m, L), nan)
        self.last_upd = np.full(m, -1); self.prev_vol = [None] * m
        self.buf = [dict() for _ in range(m)]; self.trades_cur = [[] for _ in range(m)]
        self.S = nan; self.S_last_tick = -10 ** 9; self.S_raw = nan; self.spot_buf = None; self.S_tick_any = -10 ** 9
        self.mid_valid_last = np.full(m, nan); self.mid_valid_sec = np.full(m, -10 ** 9)
        self.dl = np.zeros(m); self.vg = np.zeros(m); self.greek_sec = np.full(m, -10 ** 9)
        self.cur = None; self.first_tick = None; self.prev_dec = None
        self.buf_mid = [None] * m; self.feat_mid = np.full(m, nan); self.raw_q = [None] * m
        self.iv_c = np.full(m, nan); self.iv_n = np.full(m, 99); self.F_c = np.full(m, nan); self.F_n = np.full(m, 99)
        self.debug = False; self.dbg = {}
        self.mids = np.full((m, self.n), nan); self.fresh = np.zeros((m, self.n), bool)
        self.n_fills_logged = 0; self.n_ev_logged = 0
        assert not os.path.exists(os.path.join(out_dir, "fills.csv")), \
            f"{out_dir} already holds a run - every run gets its own directory (no mixing of runs)"
        os.makedirs(out_dir, exist_ok=True); self.out = out_dir
        self.run_id = run_id; self.params_sha = hashlib.sha256(json.dumps(P, sort_keys=True).encode()).hexdigest()[:16]
        self.stats = {"ticks": 0, "late_ticks": 0, "volume_resets": 0, "greeks_with_stale_spot": 0}
        self.status = "running"
        self.log = EventLog(os.path.join(out_dir, "events.csv"), run_id)
        self.fills_f = open(os.path.join(out_dir, "fills.csv"), "a", encoding="utf-8")
        if self.fills_f.tell() == 0:
            self.fills_f.write("time,token,symbol,side,price,flatten\n")
        self.min_f = open(os.path.join(out_dir, "minutes.csv"), "a", encoding="utf-8")
        if self.min_f.tell() == 0:
            self.min_f.write("time,net_pnl_mark,inventory_lots,delta_units,vega_rs,fills,order_actions,p_stressed,feed_fresh\n")
        self.log.add(ist_now(), 9, f"{inst} {day} m={m}")

    def hms(self, u):
        return f"{u // 3600:02d}:{u % 3600 // 60:02d}:{u % 60:02d}"

    # ---------------------------------------------------------------- ticks
    def on_tick(self, recv_sod, token, lp, vol, bp, bq, ap, aq):
        u = int(math.floor(recv_sod))
        self.stats["ticks"] += 1
        if self.first_tick is None:
            self.first_tick = u
        if self.cur is not None and u < self.cur:              # its second is already final: counted, applied to the
            self.stats["late_ticks"] += 1                      # current second (never rewrites the past)
        self.advance_to(u - 1)
        if self.cur is None:
            self.cur = u
        if self.hmm_tok is not None and token == self.hmm_tok:
            if lp and lp > 0:
                self.S_hmm = lp
            return
        if token == self.spot_tok:
            if lp and lp > 0:
                self.spot_buf = lp; self.S_raw = lp; self.S_tick_any = u
            return
        i = self.idx.get(token)
        if i is None:
            return
        if self.prev_vol[i] is not None and vol is not None and vol < self.prev_vol[i]:
            self.stats["volume_resets"] += 1                   # cumulative volume went DOWN: no trade inferred
        if self.prev_vol[i] is not None and vol is not None and vol - self.prev_vol[i] > 0 and lp and lp > 0:
            self.trades_cur[i].append((float(lp), float(vol - self.prev_vol[i])))
        if vol is not None:
            self.prev_vol[i] = vol
        self.raw_q[i] = (bp[0], ap[0], recv_sod)               # build_iv snapshots use the LAST RAW quote
        if bp[0] > 0 and ap[0] > bp[0]:                       # valid book update
            b = self.buf[i]
            for j in range(L):
                if bp[j] > 0:
                    b[("b", j)] = (bp[j], bq[j])
                if ap[j] > 0:
                    b[("a", j)] = (ap[j], aq[j])
            b["has"] = True
            self.buf_mid[i] = (bp[0] + ap[0]) / 2

    # ---------------------------------------------------------------- one second
    def advance_to(self, u_last):
        if self.cur is None:
            return
        while self.cur <= u_last:
            self.finalize(self.cur)
            self.cur += 1

    def finalize(self, u):
        m = self.m
        if u == self.g0:            # backtest loader keeps only in-grid updates for the BOOK (day_arrays reindexes to
            nan = np.nan            # 09:20); the features keep the continuous mid/index (toxicity_features unions)
            self.bpx[:] = nan; self.bqt[:] = nan; self.apx[:] = nan; self.aqt[:] = nan; self.last_upd[:] = -1
            self.S_last_tick = -10 ** 9
        for i in range(m):
            b = self.buf[i]
            if b:
                for (side, j), (px, qt) in ((k, v) for k, v in b.items() if k != "has"):
                    if side == "b":
                        self.bpx[i, j] = px; self.bqt[i, j] = qt
                    else:
                        self.apx[i, j] = px; self.aqt[i, j] = qt
                if b.get("has"):
                    self.last_upd[i] = u
                self.buf[i] = {}
        if self.spot_buf is not None:
            self.S = self.spot_buf; self.S_last_tick = u; self.spot_buf = None
        age = np.where(self.last_upd >= 0, u - self.last_upd, 1e9).astype(float)
        bb = self.bpx[:, 0].copy(); ba = self.apx[:, 0].copy(); mid = (bb + ba) / 2
        for i in range(m):                                     # continuous last valid mid for the signals
            if self.buf_mid[i] is not None:
                self.feat_mid[i] = self.buf_mid[i]; self.buf_mid[i] = None
        okm = np.isfinite(mid) & (self.last_upd == u)
        self.mid_valid_last = np.where(okm, mid, self.mid_valid_last); self.mid_valid_sec = np.where(okm, u, self.mid_valid_sec)
        trades = self.trades_cur; self.trades_cur = [[] for _ in range(m)]
        t = u - self.g0
        if 0 <= t < self.n:
            self.mids[:, t] = mid
            self.fresh[:, t] = np.isfinite(mid) & np.isfinite(bb) & np.isfinite(ba) & (bb > 0) & (ba > bb) & (age <= self.max_age)
            if t >= 1 and self.prev_dec is not None:
                d = self.prev_dec
                self.eng.step(t - 1, d["mid"], d["bb"], d["ba"], d["age"], d["bpx"], d["bqt"], d["apx"], d["aqt"],
                              d["pb"], d["pa"], d["wd"], d["dl"], d["vg"], d["known"],
                              bb, ba, age, self.bpx, self.bqt, self.apx, self.aqt, trades)
                self.flush(u)
            spot_age = u - self.S_last_tick
            pb, pa, wd, lag = self.feat.second(self.S, spot_age, self.feat_mid.copy(), age)
            if self.debug:
                self.dbg.setdefault("pb", np.zeros((m, self.n), bool))[:, t] = pb
                self.dbg.setdefault("pa", np.zeros((m, self.n), bool))[:, t] = pa
                self.dbg.setdefault("wd", np.zeros((m, self.n), np.int64))[:, t] = wd
                self.dbg.setdefault("lag", np.full((m, self.n), np.nan))[:, t] = lag
                self.dbg.setdefault("dl", np.full((m, self.n), np.nan))[:, t] = self.dl
                self.dbg.setdefault("known", np.zeros((m, self.n), bool))[:, t] = (u - self.greek_sec) <= GREEK_MAX_AGE_S
            known = (u - self.greek_sec) <= GREEK_MAX_AGE_S
            self.prev_dec = {"mid": mid, "bb": bb, "ba": ba, "age": age, "bpx": self.bpx.copy(), "bqt": self.bqt.copy(),
                             "apx": self.apx.copy(), "aqt": self.aqt.copy(), "pb": pb, "pa": pa, "wd": wd,
                             "dl": np.where(known, self.dl, 0.0), "vg": np.where(known, self.vg, 0.0), "known": known}
            if (u + 1) % 60 == 0:
                self.minute_line(u)
        stamp = u + 1                                          # minute snapshots 09:16..15:29 (build_iv grid)
        if stamp % 60 == 0 and sod("09:16:00") <= stamp <= sod("15:29:00") and self.first_tick is not None \
                and stamp >= math.ceil(self.first_tick / 60) * 60:
            self.snapshot(stamp)

    def snapshot(self, stamp):
        S = self.S_raw if self.S_raw > 0 else None
        if S is not None and (stamp - 1 - self.S_tick_any) > 60:   # build_iv also uses the last index print, any age;
            self.stats["greeks_with_stale_spot"] += 1              # kept for backtest parity, counted for the report
        smid = np.full(self.m, np.nan); qage = np.full(self.m, np.inf)
        for i, rq in enumerate(self.raw_q):                   # build_iv: valid = bid > 0, ask > 0, ask >= bid
            if rq is not None:
                b_, a_, ts_ = rq
                qage[i] = stamp - ts_
                if b_ > 0 and a_ > 0 and a_ >= b_:
                    smid[i] = 0.5 * (b_ + a_)
        self.feat.minute(stamp, S, smid, qage, None if self.hmm_tok is None else (self.S_hmm if self.S_hmm > 0 else None))
        if S is None:
            return
        # risk-layer Greeks (risk.second_greeks): own-leg mid IV, Black-76 forward delta and vega per lot
        T = np.maximum((self.exp_s - stamp) / YEAR_S, 0.0); D = np.exp(-R * T)
        iv, F = self.feat.iv_own, self.feat.F_last
        if iv is None or F is None:
            return
        # risk.second_greeks: own-leg IV and F carried forward at most 5 snapshot rows, Greeks recomputed with the
        # CURRENT T; then each value is held for at most 300 s at the second level
        good_iv = np.isfinite(iv) & (iv > 0)
        self.iv_c = np.where(good_iv, iv, self.iv_c); self.iv_n = np.where(good_iv, 0, self.iv_n + 1)
        iv = np.where(self.iv_n <= 5, self.iv_c, np.nan)
        good_F = np.isfinite(F) & (F > 0)
        self.F_c = np.where(good_F, F, self.F_c); self.F_n = np.where(good_F, 0, self.F_n + 1)
        F = np.where(self.F_n <= 5, self.F_c, np.nan)
        ok = np.isfinite(iv) & (iv > 0) & np.isfinite(F) & (F > 0) & (T > 0)
        sT = iv * np.sqrt(np.maximum(T, 1e-6))
        with np.errstate(divide="ignore", invalid="ignore"):
            d1 = (np.log(F / self.K) + 0.5 * sT * sT) / sT
            pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
        delta = np.where(self.call, D * ncdf(d1), -D * ncdf(-d1)); vega = D * F * pdf * np.sqrt(np.maximum(T, 1e-6))
        self.dl = np.where(ok, delta * self.lot, self.dl); self.vg = np.where(ok, vega * self.lot / 100.0, self.vg)
        self.greek_sec = np.where(ok, stamp, self.greek_sec)

    # ---------------------------------------------------------------- output
    def flush(self, u):
        e = self.eng
        for (i, s, side, px, fl) in e.fills[self.n_fills_logged:]:
            self.fills_f.write(f"{self.hms(self.g0 + s)},{self.tok[i]},{self.ins[i].get('tradingsymbol', '')},{side},{px:.2f},{int(fl)}\n")
        self.n_fills_logged = len(e.fills)
        for (t, code, v) in e.events[self.n_ev_logged:]:
            self.log.add(self.hms(self.g0 + t), code, f"{v:.0f}")
        self.n_ev_logged = len(e.events)

    def marks(self):
        """Inventory valued at each option's last mid INSIDE the grid (up to 15:25), exactly like the backtest."""
        last_t = self.cur - 1 - self.g0 if self.cur is not None else -1
        last_t = min(max(last_t, 0), self.n - 1)
        out = np.zeros(self.m)
        for i in range(self.m):
            row = self.mids[i, :last_t + 1]
            k = np.flatnonzero(np.isfinite(row))
            out[i] = float(row[k[-1]]) if len(k) else 0.0
        return out

    def minute_line(self, u):
        e = self.eng
        q = np.array(e.q); d = self.prev_dec
        self.min_f.write(f"{self.hms(u + 1)},{e.pnl(self.marks()):.0f},{int(np.abs(q).sum())},{float((q * d['dl']).sum()):.0f},"
                         f"{float((q * d['vg']).sum()):.0f},{len(e.fills)},{e.used_day},{self.feat.p_stressed:.3f},"
                         f"{int(self.fresh[:, u - self.g0].sum())}/{self.m}\n")
        self.min_f.flush(); self.fills_f.flush()

    def finish(self, status="complete"):
        self.status = status
        self.advance_to(self.gend)
        e = self.eng; self.flush(self.gend)
        F = np.array(e.fills, dtype=float).reshape(-1, 5)
        mk = []
        if len(F):
            fi = F[:, 0].astype(int); ft = F[:, 1].astype(int); fs = F[:, 2]; fp = F[:, 3]
            ok = (ft >= 1) & (ft + 1 < self.n) & self.fresh[fi, ft - 1] & self.fresh[fi, np.minimum(ft + 1, self.n - 1)] & (F[:, 4] == 0)
            ref = self.mids[fi, ft - 1].astype(float)
            mk = ((self.mids[fi, np.minimum(ft + 1, self.n - 1)] - ref) * fs * self.lot)[ok]
            spread = ((ref - fp) * fs * self.lot)[ok]
        rep = {"inst": self.inst, "date": self.day, "options": self.m, "fills": len(e.fills),
               "flatten_fills": int(F[:, 4].sum()) if len(F) else 0, "net_pnl_rs": e.pnl(self.marks()),
               "costs_rs": e.cost, "end_inventory_lots": int(np.abs(np.array(e.q)).sum()),
               "order_actions_wanted": e.used_day, "kite_daily_limit": 5000, "halted_at": self.hms(self.g0 + e.halt_t) if e.halt_t >= 0 else None,
               "feed_dead_seconds": e.dead_s, "events": len(e.events),
               "spread_per_fill": float(np.mean(spread)) if len(mk) else None,
               "markout_1s_per_fill": float(np.mean(mk)) if len(mk) else None, "fills_scored": int(len(mk)),
               "end_inventory_stale_mark_lots": int(sum(abs(e.q[i]) for i in range(self.m)
                                                         if self.gend - self.mid_valid_sec[i] > 300)),
               "run_id": self.run_id, "params_sha256_16": self.params_sha, "status": self.status, **self.stats,
               **getattr(self, "feed_stats", {}),
               "order_actions_note": "actions the strategy WANTS; Kite allows 5,000/day - not executable as-is",
               "note": "shadow: would-be fills under the backtest queue model (modelled, not exchange executions); "
                       "no orders sent; frozen v1 strategy; P&L marks = last valid mid (stale marks counted above)"}
        with open(os.path.join(self.out, "report.json"), "w") as f:
            json.dump(rep, f, indent=1)
        np.savez_compressed(os.path.join(self.out, "mids.npz"), mids=self.mids, fresh=self.fresh, tokens=np.array(self.tok))
        self.log.add(ist_now(), 10, f"net {rep['net_pnl_rs']:.0f}")
        self.fills_f.close(); self.min_f.close()
        return rep


# -------------------------------------------------------------------- data sources
def run_offline(sh, day_dir, regime_dir=None):
    """regime_dir: the day folder holding the regime index (BANKNIFTY runs on the NIFTY regime, whose index ticks are
    in the NIFTY logger's folder, not in BANKNIFTY's)."""
    import pandas as pd
    cols = ["instrument_token", "recv", "last_price", "volume_traded"] + \
           [f"{s}_{f}_{i}" for s in ("bid", "ask") for f in ("price", "qty") for i in range(1, L + 1)]
    def read(path):
        """Cleaned files (PC) have 'recv'; the EC2 logger's raw files have 'local_received_at' (ISO text, +05:30)."""
        import glob as _g
        import pyarrow.parquet as pq
        files = sorted(_g.glob(os.path.join(path, "*.parquet"))) or [path]
        names = set(pq.read_schema(files[0]).names)
        tcol = "recv" if "recv" in names else "local_received_at"
        d = pd.read_parquet(path, columns=[tcol if c == "recv" else c for c in cols])
        return d.rename(columns={tcol: "recv"})
    df = read(day_dir)
    df = df[df["instrument_token"].isin(set(sh.tok) | {sh.spot_tok} | ({sh.hmm_tok} if sh.hmm_tok else set()))]
    if sh.hmm_tok and not (df["instrument_token"] == sh.hmm_tok).any():
        assert regime_dir, f"regime index {sh.hmm_tok} is not in {day_dir}: pass the regime instrument's day folder"
        rg = read(regime_dir)
        df = pd.concat([df, rg[rg["instrument_token"] == sh.hmm_tok]], ignore_index=True)
    r = df["recv"]
    if pd.api.types.is_numeric_dtype(r):
        mx = r.max(); unit = "ns" if mx > 1e17 else "us" if mx > 1e14 else "ms" if mx > 1e11 else "s"
        r = pd.to_datetime(r, unit=unit, utc=True)
    else:
        r = pd.to_datetime(r, utc=True, format="ISO8601") if r.astype(str).str.contains(r"[+-]\d\d:\d\d$").any() \
            else pd.to_datetime(r)
    if r.dt.tz is not None:
        r = r.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    r = r.astype("datetime64[ns]")
    df = df.assign(recv=r).sort_values(["recv", "instrument_token"], kind="stable")
    sec = (df["recv"] - df["recv"].dt.normalize()).dt.total_seconds().values
    A = {c: df[c].values for c in cols if c != "recv"}
    for k in range(len(df)):
        bp = [A[f"bid_price_{j}"][k] for j in range(1, L + 1)]; bq = [A[f"bid_qty_{j}"][k] for j in range(1, L + 1)]
        ap = [A[f"ask_price_{j}"][k] for j in range(1, L + 1)]; aq = [A[f"ask_qty_{j}"][k] for j in range(1, L + 1)]
        v = A["volume_traded"][k]
        sh.on_tick(sec[k], int(A["instrument_token"][k]), A["last_price"][k], None if v != v else v, bp, bq, ap, aq)
    return sh.finish()


def run_live(shadows, api_key, access_token):
    """ONE Kite WebSocket for all instruments (Kite allows 3 per API key; the two loggers already use 2).
    Ticks are stamped on arrival; the loop drains ALL queued ticks before closing a second, so a second is only
    finalised after every tick that arrived in it has been applied. KiteTicker reconnects by itself; on_connect
    resubscribes each time. Incidents, queue depth and processing lag go into the report."""
    from kiteconnect import KiteTicker
    q = queue.Queue(maxsize=200000)
    kws = KiteTicker(api_key, access_token)
    allt = sorted({t for sh in shadows for t in sh.tok + [sh.spot_tok] + ([sh.hmm_tok] if sh.hmm_tok else [])})
    feed = {"connects": 0, "closes": 0, "errors": 0, "dropped_ticks": 0, "max_queue": 0, "max_lag_s": 0.0}

    def on_ticks(ws, ticks):
        now = time.time()
        for tk in ticks:
            try:
                q.put_nowait((now, tk))
            except queue.Full:
                feed["dropped_ticks"] += 1

    def on_connect(ws, resp):
        feed["connects"] += 1
        ws.subscribe(allt); ws.set_mode(ws.MODE_FULL, allt)
        print(ist_now()[11:], f"connected (#{feed['connects']}), subscribed", len(allt), "tokens", flush=True)

    def on_close(ws, c, r):
        feed["closes"] += 1; print(ist_now()[11:], "closed", c, r, flush=True)

    def on_error(ws, c, r):
        feed["errors"] += 1; print(ist_now()[11:], "error", c, r, flush=True)

    kws.on_ticks = on_ticks; kws.on_connect = on_connect; kws.on_close = on_close; kws.on_error = on_error
    kws.connect(threaded=True)
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))

    def now_sod(ts):
        d = dt.datetime.fromtimestamp(ts, ist)
        return d.hour * 3600 + d.minute * 60 + d.second + d.microsecond / 1e6

    def apply(ts, tk):
        depth = tk.get("depth") or {}
        buy = depth.get("buy") or []; sell = depth.get("sell") or []
        bp = [float(buy[j]["price"]) if j < len(buy) else 0.0 for j in range(L)]
        bq = [float(buy[j]["quantity"]) if j < len(buy) else 0.0 for j in range(L)]
        ap = [float(sell[j]["price"]) if j < len(sell) else 0.0 for j in range(L)]
        aq = [float(sell[j]["quantity"]) if j < len(sell) else 0.0 for j in range(L)]
        vol = tk.get("volume_traded", tk.get("volume"))
        u = now_sod(ts)
        for sh in shadows:
            sh.on_tick(u, int(tk["instrument_token"]), float(tk.get("last_price") or 0.0), vol, bp, bq, ap, aq)

    end = max(sh.gend for sh in shadows) + 2
    last_print = 0
    status = "complete"
    try:
        while True:
            try:
                ts, tk = q.get(timeout=0.2)
                apply(ts, tk)
                while True:                                    # drain everything already queued
                    try:
                        ts, tk = q.get_nowait()
                    except queue.Empty:
                        break
                    apply(ts, tk)
                feed["max_lag_s"] = max(feed["max_lag_s"], time.time() - ts)
            except queue.Empty:
                pass
            feed["max_queue"] = max(feed["max_queue"], q.qsize())
            u_now = now_sod(time.time())
            if u_now - math.floor(u_now) > 0.25 and q.empty():   # a second is final 250 ms after it ends
                for sh in shadows:
                    if sh.cur is None:
                        sh.cur = int(math.floor(u_now)) - 1
                    sh.advance_to(int(math.floor(u_now)) - 1)
            if u_now - last_print >= 60:
                last_print = u_now
                print(ist_now()[11:], " | ".join(f"{sh.inst}: fills {len(sh.eng.fills):,} net {sh.eng.pnl(sh.marks()):,.0f} "
                                                 f"late {sh.stats['late_ticks']}" for sh in shadows),
                      f"| queue max {feed['max_queue']} lag max {feed['max_lag_s']:.2f}s", flush=True)
            if u_now >= end:
                break
    except BaseException as ex:                                 # Ctrl+C or a crash: still write an honest report
        status = f"INCOMPLETE ({type(ex).__name__}: {ex})"
        print(ist_now()[11:], "stopping:", status, flush=True)
    finally:
        try:
            kws.close()
        except Exception:
            pass
    for sh in shadows:
        sh.feed_stats = dict(feed)
    return [sh.finish(status) for sh in shadows]


def instruments_for(inst, day, manifest=None, tokenmap=None):
    if tokenmap:
        import pandas as pd
        tm = pd.read_parquet(tokenmap); tm["date"] = tm["date"].astype(str).str[:10]
        tm = tm[(tm["date"] == day) & tm["opt_type"].isin(["CE", "PE"])]
        return [{"instrument_token": int(r.instrument_token), "tradingsymbol": str(getattr(r, "tradingsymbol", "")),
                 "strike": float(r.strike), "expiry": str(r.expiry)[:10], "instrument_type": r.opt_type} for r in tm.itertuples()]
    base = os.path.expanduser("~/nifty_mbp5_data" if inst == "nifty" else "~/banknifty_mbp5_data")
    man = manifest or os.path.join(base, "_manifests", f"universe_{day}.json")
    return json.load(open(man))["instruments"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", default="both", choices=["nifty", "banknifty", "both"])
    ap.add_argument("--params", default="live_params.json")
    ap.add_argument("--manifest", default=None, help="universe json (single instrument; default: today's from the logger)")
    ap.add_argument("--offline", default=None, help="logged day directory to replay instead of the live feed (one instrument)")
    ap.add_argument("--tokenmap", default=None, help="offline: token_map.parquet instead of a manifest")
    ap.add_argument("--regime-dir", default=None, help="offline BANKNIFTY: NIFTY's day folder (regime index ticks)")
    ap.add_argument("--out", default="shadow_out")
    a = ap.parse_args()
    P = json.load(open(a.params))
    insts = ["nifty", "banknifty"] if a.inst == "both" else [a.inst]
    if a.offline:
        assert len(insts) == 1, "offline mode replays one instrument's day directory: pass --inst nifty or banknifty"
        day = a.offline.rstrip("/\\").split("date=")[-1]
    else:
        day = dt.datetime.now(dt.timezone(dt.timedelta(hours=5, minutes=30))).date().isoformat()
    run_id = time.strftime("%Y%m%dT%H%M%S") + f"-{os.getpid()}" + ("-offline" if a.offline else "-live")
    shadows = []
    for inst in insts:
        ins = instruments_for(inst, day, a.manifest, a.tokenmap)
        assert ins, f"no instruments for {inst} {day}"
        shadows.append(Shadow(inst, day, ins, P, os.path.join(a.out, inst, day, run_id), run_id))
    if a.offline:
        reps = [run_offline(shadows[0], a.offline, a.regime_dir)]
    else:
        tok = json.load(open(os.path.expanduser("~/kite_access_token.json")))
        assert tok.get("date") == day, "kite_access_token.json is not from today - start the loggers (and log in) first"
        key = os.environ.get("KITE_API_KEY") or os.environ.get("API_KEY")
        assert key, "API key not found: run   set -a; . /etc/nifty-kite.env; set +a   first"
        reps = run_live(shadows, key, tok["access_token"])
    print(json.dumps(reps, indent=1))


if __name__ == "__main__":
    main()
