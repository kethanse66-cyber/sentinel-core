"""SENTINEL Sec 2.5 - robust implied-volatility inversion.

Model: Black-76 on the forward F implied by put-call parity, discount factor D = exp(-rT).
Every option is inverted through its out-of-the-money counterpart (same IV by parity),
so the solver only ever sees time value, which is the well-conditioned part of the price.

Solver: vectorised safeguarded Newton. Each element keeps a bracket [lo, hi] that always
contains the root; a Newton step that leaves the bracket (or has tiny vega) is replaced by a
geometric bisection. Start point is the Manaster-Koehler inflection point sqrt(2|ln F/K| / T).

Status codes returned with every IV:
    0 OK                converged
    1 BAD_INPUT         NaN, non-positive price/F/K/T/D
    2 NO_TIME_VALUE     price at or below intrinsic (IV undefined / not resolvable)
    3 ABOVE_UPPER       price at or above the no-arbitrage upper bound
    4 NO_CONVERGENCE    iteration limit hit (should never happen; reported, never hidden)

Run `python iv.py` for the self-test suite.
"""
import time
import numpy as np
from scipy.special import ndtr

OK, BAD_INPUT, NO_TIME_VALUE, ABOVE_UPPER, NO_CONVERGENCE = 0, 1, 2, 3, 4
STATUS_NAMES = {0: "ok", 1: "bad_input", 2: "no_time_value", 3: "above_upper", 4: "no_convergence"}
SIG_LO, SIG_HI = 1e-6, 20.0
_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def black76(F, K, T, sigma, D=1.0, call=True):
    """Black-76 price. Arrays broadcast. sigma annualised, T in years."""
    F, K, T, sigma, D, call = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, D)), np.asarray(call, bool))
    sT = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT * sT) / sT
    d2 = d1 - sT
    c = D * (F * ndtr(d1) - K * ndtr(d2))
    p = D * (K * ndtr(-d2) - F * ndtr(-d1))
    return np.where(call, c, p)


def vega76(F, K, T, sigma, D=1.0):
    """dPrice/dsigma (per 1.00 of vol)."""
    sT = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(F / K) + 0.5 * sT * sT) / sT
    return D * F * np.exp(-0.5 * d1 * d1) * _INV_SQRT_2PI * np.sqrt(T)


def implied_vol(price, F, K, T, D=1.0, call=True, tol=1e-12, max_iter=100, min_time_value=1e-9):
    """Vectorised implied volatility. Returns (iv, status) arrays; iv is NaN unless status == 0."""
    price, F, K, T, D = (np.asarray(x, float) for x in (price, F, K, T, D))
    call = np.asarray(call, bool)
    price, F, K, T, D, call = np.broadcast_arrays(price, F, K, T, D, call)
    shape = price.shape
    price, F, K, T, D, call = (a.ravel().copy() for a in (price, F, K, T, D, call))

    iv = np.full(price.shape, np.nan)
    status = np.full(price.shape, OK, dtype=np.int8)

    bad = ~(np.isfinite(price) & np.isfinite(F) & np.isfinite(K) & np.isfinite(T) & np.isfinite(D)) \
        | (price <= 0) | (F <= 0) | (K <= 0) | (T <= 0) | (D <= 0)
    status[bad] = BAD_INPUT

    # convert to the OTM counterpart: target = time value
    intrinsic = np.where(call, D * np.maximum(F - K, 0.0), D * np.maximum(K - F, 0.0))
    target = price - intrinsic
    otm_call = K >= F                       # OTM call if K >= F, else OTM put
    upper = np.where(otm_call, D * F, D * K)
    scale = D * np.sqrt(np.where(bad, 1.0, F * K))
    no_tv = ~bad & (target <= min_time_value * scale)
    above = ~bad & ~no_tv & (target >= upper)
    status[no_tv] = NO_TIME_VALUE
    status[above] = ABOVE_UPPER

    idx = np.flatnonzero(status == OK)
    if idx.size:
        f_, k_, t_, d_, c_, tgt = F[idx], K[idx], T[idx], D[idx], otm_call[idx], target[idx]
        lo = np.full(idx.size, SIG_LO)
        hi = np.full(idx.size, SIG_HI)
        hi_val = black76(f_, k_, t_, hi, d_, c_)
        too_high = hi_val < tgt                    # needs vol > SIG_HI: treat as above bound
        x = np.abs(np.log(f_ / k_))
        sig = np.clip(np.sqrt(2.0 * x / t_), 0.05, 3.0)     # Manaster-Koehler start, clipped
        sig = np.where(sig <= 0.05, 0.25, sig)
        active = ~too_high
        conv = np.zeros(idx.size, bool)
        tol_abs = tol * np.maximum(tgt, 1e-300) + 1e-14 * scale[idx]
        for _ in range(max_iter):
            a = np.flatnonzero(active & ~conv)
            if a.size == 0:
                break
            s = sig[a]
            p = black76(f_[a], k_[a], t_[a], s, d_[a], c_[a])
            diff = p - tgt[a]
            done = np.abs(diff) <= tol_abs[a]
            conv[a[done]] = True
            up = diff > 0
            hi[a] = np.where(up, np.minimum(hi[a], s), hi[a])
            lo[a] = np.where(~up, np.maximum(lo[a], s), lo[a])
            v = vega76(f_[a], k_[a], t_[a], s, d_[a])
            with np.errstate(divide="ignore", invalid="ignore"):
                newton = s - diff / v
            ok_step = np.isfinite(newton) & (newton > lo[a]) & (newton < hi[a]) & (v > 1e-300)
            bis = np.sqrt(lo[a] * hi[a])
            nxt = np.where(ok_step, newton, bis)
            # bracket collapsed to machine precision -> converged
            tight = (hi[a] - lo[a]) <= 1e-15 * hi[a]
            conv[a[tight & ~done]] = True
            sig[a] = np.where(done, s, nxt)
        res = np.where(conv, sig, np.nan)
        st = np.where(conv, OK, NO_CONVERGENCE).astype(np.int8)
        st[too_high] = ABOVE_UPPER
        res[too_high] = np.nan
        iv[idx] = res
        status[idx] = st
    return iv.reshape(shape), status.reshape(shape)


# ----------------------------------------------------------------------------- self-test
def _self_test():
    from scipy.optimize import brentq
    print("SENTINEL iv.py self-test\n")
    passed = True

    # 1. round-trip over a wide grid
    F = 25000.0
    m = np.linspace(0.7, 1.3, 61)
    Ts = np.array([1 / 525600, 30 / 525600, 1 / 365, 7 / 365, 30 / 365, 1.0])
    sigs = np.array([0.03, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0])
    KK, TT, SS = np.meshgrid(F * m, Ts, sigs, indexing="ij")
    KK, TT, SS = KK.ravel(), TT.ravel(), SS.ravel()
    for call in (True, False):
        px = black76(F, KK, TT, SS, 1.0, call)
        iv, st = implied_vol(px, F, KK, TT, 1.0, call)
        tv = px - np.where(call, np.maximum(F - KK, 0), np.maximum(KK - F, 0))
        vg = vega76(F, KK, TT, SS)
        resolvable = (tv > 1e-4) & (vg * 1e-6 > 1e-9)      # time value > Rs 0.0001 (tick is 0.05)
        ok = st == OK
        err = np.abs(iv - SS)[resolvable & ok]
        reprice = np.abs(black76(F, KK, TT, iv, 1.0, call) - px)[ok]
        miss = (resolvable & ~ok).sum()
        name = "calls" if call else "puts "
        good = (err.max() < 1e-6) and (miss == 0) and (st != NO_CONVERGENCE).all()
        passed &= good
        print(f"[{'PASS' if good else 'FAIL'}] round-trip {name}: {resolvable.sum()} resolvable cases, "
              f"{miss} unsolved, max vol error {err.max():.2e}, max reprice error Rs {reprice.max():.2e}")

    # 2. call and put at the same strike give the same IV (parity)
    D = np.exp(-0.065 * 7 / 365)
    K = np.linspace(22000, 28000, 25)
    sig_true = 0.12 + 0.3 * (np.log(K / F)) ** 2
    c = black76(F, K, 7 / 365, sig_true, D, True)
    p = black76(F, K, 7 / 365, sig_true, D, False)
    ivc, _ = implied_vol(c, F, K, 7 / 365, D, True)
    ivp, _ = implied_vol(p, F, K, 7 / 365, D, False)
    d = np.nanmax(np.abs(ivc - ivp))
    good = d < 1e-9
    passed &= good
    print(f"[{'PASS' if good else 'FAIL'}] call/put parity consistency: max |IV_call - IV_put| = {d:.2e}")

    # 3. edge cases
    cases = [
        ("price below intrinsic", implied_vol(900.0, 26000, 25000, 0.02, 1.0, True)[1], NO_TIME_VALUE),
        ("price exactly intrinsic", implied_vol(1000.0, 26000, 25000, 0.02, 1.0, True)[1], NO_TIME_VALUE),
        ("price above upper bound", implied_vol(26001.0, 26000, 25000, 0.02, 1.0, True)[1], ABOVE_UPPER),
        ("T = 0", implied_vol(50.0, 25000, 25000, 0.0, 1.0, True)[1], BAD_INPUT),
        ("NaN price", implied_vol(np.nan, 25000, 25000, 0.02, 1.0, True)[1], BAD_INPUT),
        ("negative price", implied_vol(-1.0, 25000, 25000, 0.02, 1.0, True)[1], BAD_INPUT),
        ("1 minute to expiry ATM", implied_vol(black76(25000, 25000, 1 / 525600, 0.15), 25000, 25000, 1 / 525600)[1], OK),
    ]
    for name, got, exp in cases:
        good = int(got) == exp
        passed &= good
        print(f"[{'PASS' if good else 'FAIL'}] edge: {name:28s} -> {STATUS_NAMES[int(got)]}")

    # 4. agreement with scipy brentq on random cases
    rng = np.random.default_rng(7)
    n = 2000
    Fr = rng.uniform(20000, 60000, n)
    Kr = Fr * np.exp(rng.normal(0, 0.05, n))
    Tr = rng.uniform(1 / 1440 / 365, 30 / 365, n)
    Sr = rng.uniform(0.05, 1.0, n)
    Cr = rng.random(n) < 0.5
    Pr = black76(Fr, Kr, Tr, Sr, 1.0, Cr)
    ivr, str_ = implied_vol(Pr, Fr, Kr, Tr, 1.0, Cr)
    diffs = []
    for i in range(n):
        if str_[i] != OK:
            continue
        g = lambda s: black76(Fr[i], Kr[i], Tr[i], s, 1.0, Cr[i]) - Pr[i]
        try:
            b = brentq(g, 1e-6, 20.0, xtol=1e-14, rtol=1e-14, maxiter=500)
            diffs.append(abs(b - ivr[i]))
        except ValueError:
            pass
    diffs = np.array(diffs)
    good = diffs.max() < 1e-6
    passed &= good
    print(f"[{'PASS' if good else 'FAIL'}] vs scipy brentq: {len(diffs)} cases, max difference {diffs.max():.2e}")

    # 5. speed
    n = 1_000_000
    Fs = np.full(n, 25000.0)
    Ks = 25000 * np.exp(rng.normal(0, 0.03, n))
    Ts_ = rng.uniform(1 / 365, 14 / 365, n)
    Ss = rng.uniform(0.08, 0.4, n)
    Cs = Ks >= Fs
    Ps = black76(Fs, Ks, Ts_, Ss, 1.0, Cs)
    t0 = time.perf_counter()
    _, sts = implied_vol(Ps, Fs, Ks, Ts_, 1.0, Cs)
    dt = time.perf_counter() - t0
    br = ", ".join(f"{STATUS_NAMES[k]} {(sts == k).mean() * 100:.2f}%" for k in np.unique(sts))
    print(f"[INFO] speed: {n:,} inversions in {dt:.2f}s ({n / dt / 1e6:.2f}M per second); {br}")
    good = not (sts == NO_CONVERGENCE).any()
    passed &= good
    print(f"[{'PASS' if good else 'FAIL'}] no convergence failures in 1M random cases")

    print("\nALL TESTS PASS" if passed else "\nSOME TESTS FAILED")
    return passed


if __name__ == "__main__":
    import sys
    sys.exit(0 if _self_test() else 1)
