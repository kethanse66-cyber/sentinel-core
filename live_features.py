"""SENTINEL live shadow - strategy D's two signals computed online, second by second, with no look-ahead.

Same definitions as the batch pipeline (toxicity_features.py, build_iv.py, regime_hmm.py), rebuilt to run on a
live feed:
  stale_lag   = delta x (index price now - index price when this option's mid last changed)       Rs per unit
                unknown (no pull) when the index tick is older than 5 s or the option's book is older than 10 s
  delta       = Black-76 spot delta from the latest 1-minute IV snapshot (mid IV, forward from put-call parity on
                the 3 strikes nearest spot with fresh quotes, D = exp(-rT), expiry 15:30); an IV gap is filled from
                the same strike's other leg, else the option's previous IV
  p_stressed  = forward-filtered probability of the 'stressed' state of the frozen, Dhan-trained 2-state HMM,
                on 1-minute index bars: |1-min log return| and std of the last 5 returns (bp), rank-normal
                transformed with the TRAINING sample; each second uses the latest minute at or before it
Frozen rules (strategy D): pull bid if stale_lag x lot <= -10, pull ask if >= +10; widen 2 ticks if p_stressed >= 0.5.
Parameters (HMM, rank tables) come from live_params.json written by export_live_params.py on the PC.
"""
import math
import numpy as np
from scipy.stats import norm
from iv import implied_vol

R = 0.065
YEAR_S = 365.0 * 86400.0
SNAP_FRESH_S = 60          # build_iv.py: quotes older than this are not used for the parity forward
MAX_SPOT_AGE_S = 5
MAX_QUOTE_AGE_S = 10
STALE_RS, STRESS_P, STRESS_W = 10.0, 0.5, 2


class HMMFilter:
    """Causal forward filter of the frozen Gaussian HMM (diagonal covariances)."""

    def __init__(self, p):
        self.start = np.array(p["startprob"]); self.A = np.array(p["transmat"])
        self.mu = np.array(p["means"]); self.var = np.array(p["vars"]); self.st = int(p["stressed"])
        self.tables = [np.array(p["rank_table"][f]) for f in p["features"]]
        self.logp = None                           # log P(state | bars so far)
        self.rets = []                             # 1-min log returns (bp), for rv_5m
        self.prev_S = None
        self.p = float("nan")

    def _rank_normal(self, k, x):
        srt = self.tables[k]
        u = (np.searchsorted(srt, x, side="right") + 0.5) / (len(srt) + 1)
        return norm.ppf(np.clip(u, 1e-3, 1 - 1e-3))

    def _loglik(self, x):
        return -0.5 * np.sum(np.log(2 * np.pi * self.var) + (x - self.mu) ** 2 / self.var, axis=1)

    def bar(self, S):
        """Feed the index price at a minute stamp. Returns p_stressed after this bar (NaN until it can be computed)."""
        if S is None or not (S > 0):
            return self.p
        if self.prev_S is not None:
            r = math.log(S / self.prev_S) * 1e4
            self.rets.append(r)
            absret = abs(r)
            last5 = self.rets[-5:]
            rv = float(np.std(last5, ddof=1)) if len(last5) >= 3 else float("nan")
            if math.isfinite(absret) and math.isfinite(rv):
                x = np.array([self._rank_normal(0, absret), self._rank_normal(1, rv)])
                lb = self._loglik(x)
                if self.logp is None:
                    la = np.log(self.start + 1e-300) + lb
                else:
                    m = self.logp[:, None] + np.log(self.A + 1e-300)
                    la = np.logaddexp.reduce(m, axis=0) + lb
                self.logp = la - np.logaddexp.reduce(la)
                self.p = float(np.exp(self.logp[self.st]))
        self.prev_S = S
        return self.p


class LiveFeatures:
    """instruments: list of dicts with strike, expiry (YYYY-MM-DD), instrument_type (CE/PE), same order as the engine."""

    def __init__(self, instruments, lot, hmm_params, day):
        self.m = len(instruments); self.lot = lot
        self.K = np.array([float(x["strike"]) for x in instruments])
        self.call = np.array([x["instrument_type"] == "CE" for x in instruments])
        exp = np.array([np.datetime64(x["expiry"] + "T15:30:00") for x in instruments])
        self.exp_s = (exp - np.datetime64(day + "T00:00:00")).astype("timedelta64[s]").astype(float)  # s from midnight
        self.hmm = HMMFilter(hmm_params) if hmm_params else None
        self.delta = np.full(self.m, np.nan); self.iv_prev = np.full(self.m, np.nan)
        self.anchor_S = np.full(self.m, np.nan); self.last_mid = np.full(self.m, np.nan)
        self.iv_own = None; self.F_last = None
        self.p_stressed = float("nan"); self.first = True; self.prev_sec_mid = np.full(self.m, np.nan)

    # ---- once a minute (stamp m, using the book as of m: end of the previous second) ----
    def minute(self, sec_of_day, S, mid, quote_age, S_hmm=None):
        """S: index price as of the stamp; mid / quote_age: per option, snapshot mid and quote age in seconds.
        S_hmm: index used by the regime model if it is not this instrument's own (BANKNIFTY on the NIFTY regime)."""
        if self.hmm is not None:
            self.p_stressed = self.hmm.bar(S if S_hmm is None else S_hmm)
        if not (S and S > 0):
            return
        T = np.maximum((self.exp_s - sec_of_day) / YEAR_S, 0.0)
        D = np.exp(-R * T)
        fresh = np.isfinite(mid) & (quote_age <= SNAP_FRESH_S)
        F = np.full(self.m, np.nan)
        for e in np.unique(self.exp_s):
            sel = self.exp_s == e
            fk = []
            for k in np.unique(self.K[sel]):
                c = sel & (self.K == k) & self.call & fresh
                p = sel & (self.K == k) & ~self.call & fresh
                if c.any() and p.any():
                    d = D[sel][0]
                    fk.append((abs(k - S), k + (mid[c][0] - mid[p][0]) / d))
            fk.sort()
            F[sel] = np.median([v for _, v in fk[:3]]) if fk else S / D[sel][0]
        iv, st = implied_vol(np.where(np.isfinite(mid), mid, np.nan), F, self.K, np.maximum(T, 1e-12), D, self.call)
        iv = np.where(st == 0, iv, np.nan)
        self.iv_own = iv.copy(); self.F_last = F.copy()      # risk-layer Greeks use the own-leg IV (risk.second_greeks)
        for i in range(self.m):                       # gap: same strike's other leg, else previous IV
            if not np.isfinite(iv[i]):
                o = (self.K == self.K[i]) & (self.exp_s == self.exp_s[i]) & (self.call != self.call[i])
                cand = iv[o]
                iv[i] = cand[np.isfinite(cand)][0] if np.isfinite(cand).any() else self.iv_prev[i]
        self.iv_prev = iv
        sT = iv * np.sqrt(np.maximum(T, 1e-6))
        with np.errstate(divide="ignore", invalid="ignore"):
            d1 = (np.log(F / self.K) + 0.5 * sT * sT) / sT
        dF = D * np.where(self.call, norm.cdf(d1), norm.cdf(d1) - 1.0)
        self.delta = dF * (F / S)

    # ---- every second t ----
    def second(self, S, spot_age, mid, book_age):
        """S: index price now; spot_age: s since last index tick; mid: per option current mid; book_age: s since its
        last valid update. Returns (pull_b, pull_a, widen, stale_lag) for this second."""
        # batch rule: a change is |mid - previous mid| > 1e-9 with both known; the very first second counts as a change
        if self.first:
            changed = np.isfinite(mid); self.first = False
        else:
            with np.errstate(invalid="ignore"):
                changed = np.isfinite(mid) & np.isfinite(self.prev_sec_mid) & (np.abs(mid - self.prev_sec_mid) > 1e-9)
        self.prev_sec_mid = mid.copy()
        S_ok = S if (S and S > 0 and spot_age <= MAX_SPOT_AGE_S) else float("nan")
        self.anchor_S = np.where(changed, S_ok, self.anchor_S)
        self.last_mid = np.where(np.isfinite(mid), mid, self.last_mid)
        lag = self.delta * (S_ok - self.anchor_S)
        lag = np.where(book_age > MAX_QUOTE_AGE_S, np.nan, lag)
        lag0 = np.nan_to_num(lag * self.lot, nan=0.0)
        ps = self.p_stressed if math.isfinite(self.p_stressed) else 0.0
        widen = np.full(self.m, STRESS_W if ps >= STRESS_P else 0, dtype=np.int64)
        return lag0 <= -STALE_RS, lag0 >= STALE_RS, widen, lag
