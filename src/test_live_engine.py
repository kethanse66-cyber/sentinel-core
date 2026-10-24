"""Test: the live step engine must equal the backtest engine (controls.run_ctl) fill for fill.

Synthetic day: 8 options, trending index, random books and trades, a dead-feed stretch, a no-bid stretch.
Checked under: no brakes; risk limits; loss limit + flatten; dead-man; Kite order limits.
Run: python test_live_engine.py   (prints PASS / raises AssertionError)
"""
import numpy as np
from risk import stack_day
from controls import run_ctl, cost_rates
from live_engine import Engine, run_arrays


def synthetic(seed=0, n=2400, m=8, L=5, tick=0.05):
    rng = np.random.default_rng(seed); per = {}
    idx = np.cumsum(rng.normal(-0.02, 0.3, n))
    for tok in range(m):
        mid0 = np.round((50 + tok * 5 + idx * (0.5 if tok < m // 2 else -0.5) + rng.normal(0, .03, n)) / tick) * tick
        bb = mid0 - tick; ba = mid0 + tick
        if tok == 0:
            bb = bb.copy(); bb[300:380] = np.nan
        age = np.zeros(n)
        if tok < 6:
            age[1200:1300] = 99
        nt = rng.integers(0, 4, n); ts = np.concatenate([[0], np.cumsum(nt)]).astype(np.int64)
        tp = np.concatenate([rng.choice([mid0[i] - 2 * tick, mid0[i] - tick, mid0[i] + tick, mid0[i] + 2 * tick], nt[i])
                             for i in range(n)]).astype(float)
        per[tok] = dict(mid=(mid0 - tick + ba) / 2, bb=bb, ba=ba, age=age,
                        bpx=np.vstack([bb - i * tick for i in range(L)]), bqt=rng.integers(1, 40, (L, n)).astype(float),
                        apx=np.vstack([ba + i * tick for i in range(L)]), aqt=rng.integers(1, 40, (L, n)).astype(float),
                        tr_start=ts, tr_px=tp, tr_vol=rng.integers(1, 30, len(tp)).astype(float))
    toks = list(per); S = stack_day(per, toks, n)
    pb = rng.random((m, n)) < .05; pa = rng.random((m, n)) < .05; wd = (rng.random((m, n)) < .2).astype(np.int64) * 2
    dl = np.vstack([np.full(n, 32.5)] * (m // 2) + [np.full(n, -32.5)] * (m - m // 2))
    vg = np.full((m, n), 100.0); known = np.ones((m, n), np.bool_); known[7, 500:700] = False
    return S, pb, pa, wd, dl, vg, known, n, m, tick


def main():
    S, pb, pa, wd, dl, vg, known, n, m, tick = synthetic()
    cb, cs = cost_rates(); lot = 65.0; big = 10 ** 12; flat = 2100
    cases = {"no brakes": (np.inf, np.inf, np.inf, 0.0, (big, big, big)),
             "risk limits": (150.0, 500.0, np.inf, 0.0, (big, big, big)),
             "loss limit + flatten": (np.inf, np.inf, 3000.0, 0.0, (big, big, big)),
             "dead-man": (150.0, 500.0, np.inf, 0.5, (big, big, big)),
             "Kite limits": (150.0, 500.0, np.inf, 0.5, (10, 400, 5000))}
    for name, (Ld, Lv, loss, dm, rl) in cases.items():
        r = run_ctl(S["mid"], S["bb"], S["ba"], S["age"], S["bpx"], S["bqt"], S["apx"], S["aqt"], S["tr_start"],
                    S["tr_px"], S["tr_vol"], flat, 5, tick, 10, pb, pa, wd, 1, dl, vg, known, Ld, Lv, lot, cb, cs,
                    loss, dm, *rl)
        eng = Engine(m, lot, tick, 5, 10, flat, Ld, Lv, cb, cs, loss, dm, *rl)
        run_arrays(eng, S, pb, pa, wd, dl, vg, known)
        F = np.array(eng.fills, dtype=float).reshape(-1, 5)
        ok = (len(F) == len(r[0]) and np.array_equal(F[:, 0].astype(int), r[0]) and np.array_equal(F[:, 1].astype(int), r[1])
              and np.array_equal(F[:, 2].astype(int), r[2]) and np.allclose(F[:, 3], r[3])
              and np.array_equal(F[:, 4].astype(bool), r[4]) and eng.q == list(r[5]) and np.allclose(eng.cash, r[6])
              and np.isclose(eng.cost, r[7]) and eng.used_day == r[11] and eng.halt_t == r[12] and eng.dead_s == r[13]
              and [e[1] for e in eng.events] == list(r[9]))
        print(f"{name:22s} fills {len(F):6d}  events {len(eng.events):3d}  {'PASS' if ok else 'FAIL'}")
        assert ok, name
    print("live engine == backtest engine (controls.run_ctl) in every case")


if __name__ == "__main__":
    main()
