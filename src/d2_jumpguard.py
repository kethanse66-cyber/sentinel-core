"""SENTINEL D2 - frozen D plus an index-jump guard, PRE-REGISTERED today and judged only on future days.

Why: failure_modes.py (Oct 24) found that D's worst 5% of minutes are index-jump minutes (35-44% of them vs 3-4%
elsewhere), where the stale rule stays silent because the option reprices within the same second. That is a
hypothesis, not proof: a guard also removes good fills. Hence the placebo and the untouched prospective window.
Rule D2 = frozen D, plus: if the index moved >= J bp in one second t (|spot_ret_1s|, known at the end of t), pull
BOTH sides of EVERY option for exactly the seconds t+1 .. t+G (clipped at the session end; the grid is one
continuous session 09:20-15:25). Unknown index return -> no guard (as in D).
PLACEBO: D loses money, so ANY rule that quotes less looks better. Each setting also runs a placebo: every guard
EPISODE (a run of guarded seconds) moved PLACEBO_SHIFT_S later (or earlier, if it would pass the session end) -
same number and length of episodes, inside the session, no wrap-around, but not after the jumps. Guarded seconds,
episodes and jump seconds of both masks are saved per day. Moved episodes can overlap (or not fit at all), so a
setting is eligible only if its placebo pulls >= MIN_EXPOSURE_MATCH of the guard's seconds (pooled, development).
calibrate (default) - DEVELOPMENT days only. Grid fixed before running: J in {1.5, 2, 3} bp x G in {10, 60} s.
    Raw Rs differences are the primary record (D2 - D, D2 - placebo, placebo - D per instrument). Eligible only if
    BOTH instruments have >= MIN_DEV_DAYS complete days and, in each, D2 beats D AND its placebo on most days and
    in pooled Rs. Among eligible settings the score is the mean over instruments of (D2 - placebo) as % of D's
    pooled loss (D's pooled P&L must be negative, else the setting is ineligible). Best score = D2; none -> NO D2.
    Writes config\\d2_preregistered.json: rule, grid, all results, days used/skipped, success criterion, freeze
    date, git commit, and SHA-256 of this script and of the modules it depends on.
evaluate - only days AFTER FREEZE_DATE (the Oct 16-23 test days are NOT used: failure_modes.py looked at them).
    Refuses if any recorded hash differs. Per instrument: SUCCESS if D2's pooled Rs > D's and > placebo's AND
    D2 > D on at least half of the complete days; FAILED otherwise. Overall SUCCESS only if every instrument has
    data and passes; an instrument without complete days -> INCOMPLETE.
Usage: python d2_jumpguard.py            (calibrate, once, today)
       python d2_jumpguard.py evaluate   (Oct 30 and later)
Output: E:\\sentinel\\config\\d2_preregistered.json, reports\\d2_calibration.csv, reports\\d2_evaluation.csv
"""
import glob, hashlib, json, os, subprocess, sys, time
import numpy as np
import pandas as pd
from replay import BASE, REPORTS, INST, LOT, EXCLUDE, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from queue_model import day_arrays
from costs import fill_costs
from toxicity_features import OUT as FEAT_DIR
from strategy_d import run_d, DEV_LAST_DAY

STALE_RS, STRESS_P, STRESS_W = 10, 0.5, 2          # frozen D
GRID_J = (1.5, 2.0, 3.0)                            # bp in one second
GRID_G = (10, 60)                                   # guard length, s
FREEZE_DATE = "2026-10-24"
PLACEBO_SHIFT_S = 1800
MAX_MARK_AGE_S = 600
MIN_DEV_DAYS = 10
MIN_EXPOSURE_MATCH = 0.95                           # placebo must pull >= 95% as many seconds as the guard
REG = r"E:\sentinel\config\d2_preregistered.json"
HERE = os.path.dirname(os.path.abspath(__file__))
DEPS = ["strategy_d.py", "queue_model.py", "costs.py", "replay.py", "toxicity_features.py"]


def file_hash(path):
    with open(path, "rb") as f:                                     # line endings normalised (git on Windows)
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def hashes():
    return {os.path.basename(p): file_hash(p) for p in [os.path.abspath(__file__)] + [os.path.join(HERE, d) for d in DEPS]}


def guard_mask(r1, J, G):
    """guard[s] = True for s in t+1 .. t+G after every second t with |return| >= J."""
    r = np.where(np.isfinite(r1), r1, np.nan)                       # inf / NaN = unknown = no guard
    jump = np.nan_to_num(np.abs(r), nan=0.0) >= J
    c = np.concatenate([[0], np.cumsum(jump)])
    t = np.arange(len(r1))
    return (c[t] - c[np.maximum(t - G, 0)]) > 0, jump


def episodes(mask):
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))          # [start, end)


def placebo_mask(mask, shift):
    """Each episode moved +shift (or -shift if it would pass the end); same count and lengths, no wrap-around."""
    n = len(mask); out = np.zeros(n, np.bool_)
    for a, b in episodes(mask):
        s = shift if b + shift <= n else -shift
        if a + s < 0:                                               # cannot move inside the session: drop + count
            continue
        out[a + s:b + s] = True
    return out


def self_test():
    r = np.zeros(100); r[10] = 3.0; r[97] = -3.0; r[50] = np.nan
    for G in (1, 2, 5):
        m, _ = guard_mask(r, 2.0, G)
        exp = set(range(11, 11 + G)) | set(range(98, min(98 + G, 100)))
        assert set(np.flatnonzero(m)) == exp, (G, np.flatnonzero(m))
    m, _ = guard_mask(r, 2.0, 5)
    p = placebo_mask(m, 30)
    assert episodes(m) == [(11, 16), (98, 100)], episodes(m)
    assert episodes(p) == [(41, 46), (68, 70)], episodes(p)                     # exact mask
    assert len(episodes(p)) == len(episodes(m)) and p.sum() == m.sum()          # same count and exposure here
    q = placebo_mask(np.r_[np.zeros(10, bool), np.ones(80, bool), np.zeros(10, bool)], 30)
    assert q.sum() == 0                                                         # fits neither way: dropped (counted)
    print("[PASS] guard timing: a jump at t guards exactly t+1 .. t+G; placebo keeps episodes inside the session")


def run_day(inst, ds, settings):
    root = os.path.join(BASE, INST[inst])
    tm = pd.read_parquet(os.path.join(root, "token_map.parquet"))
    tm["date"] = tm["date"].astype(str).str[:10]
    opts = tm[(tm["date"] == ds) & tm["opt_type"].isin(["CE", "PE"])]
    feat = os.path.join(FEAT_DIR, inst, f"date={ds}", "features.parquet")
    d = os.path.join(root, f"date={ds}")
    if opts.empty or not os.path.exists(feat) or not glob.glob(os.path.join(d, "*.parquet")):
        return None, "missing clean data / token map / features"
    F = pd.read_parquet(feat, columns=["token", "t", "stale_lag", "p_stressed", "spot_ret_1s"])
    if F.empty or F.duplicated(["token", "t"]).any():
        return None, "features empty or duplicate (token, t) rows"
    if F["p_stressed"].notna().mean() < 0.5:                       # same eligibility as shadow_daily.py
        return None, "p_stressed mostly missing"
    lot = LOT[inst]
    grid, per, _ = day_arrays(d, set(opts["instrument_token"]), ds)
    n = len(grid)
    if F["t"].min() < 0 or F["t"].max() >= n:
        return None, "feature t outside the day grid"
    flat_from = int((pd.Timestamp(f"{ds} {FLATTEN_FROM}") - grid[0]).total_seconds())
    rr = F.groupby("t")["spot_ret_1s"]
    if (rr.nunique() > 1).any():
        return None, "conflicting index returns across options for one second"
    r1 = rr.first().reindex(range(n)).values                                     # bp, instrument-wide
    masks, audit = {}, {}
    for s, (J, G) in settings.items():
        m, jump = guard_mask(r1, J, G)
        p = placebo_mask(m, PLACEBO_SHIFT_S)
        masks[s], masks["placebo " + s] = m, p
        audit[s] = {"jump_secs": int(jump.sum()), "guard_secs": int(m.sum()), "placebo_secs": int(p.sum()),
                    "guard_episodes": len(episodes(m)), "placebo_episodes": len(episodes(p)),
                    "guard_share": float(m.mean())}
    Fg = dict(tuple(F.groupby("token")))
    acc = {s: 0.0 for s in ["D"] + list(masks)}
    fills = {s: 0 for s in acc}
    mark_age, no_mark, bad_age = 0, 0, 0
    for tok in set(opts["instrument_token"]):
        a = per.get(tok)
        valid = np.flatnonzero(~np.isnan(a["mid"])) if a is not None else np.array([], int)
        if valid.size == 0:
            no_mark += 1
            continue
        mark = a["mid"][valid[-1]]
        ag = a["age"][valid[-1]]
        if not (np.isfinite(ag) and ag >= 0):                       # unknown age -> day incomplete
            bad_age += 1
        else:
            mark_age = max(mark_age, (n - 1 - valid[-1]) + int(ag))
        if tok in Fg:
            g = Fg[tok].set_index("t")
            lag = g["stale_lag"].reindex(range(n)).values * lot
            ps = g["p_stressed"].reindex(range(n)).values
        else:
            lag = np.full(n, np.nan); ps = np.full(n, np.nan)
        lag0, ps0 = np.nan_to_num(lag, nan=0.0), np.nan_to_num(ps, nan=0.0)
        pb, pa = lag0 <= -STALE_RS, lag0 >= STALE_RS
        wd = np.where(ps0 >= STRESS_P, STRESS_W, 0).astype(np.int64)
        args = (a["mid"], a["bb"], a["ba"], a["age"], a["bpx"], a["bqt"], a["apx"], a["aqt"],
                a["tr_start"], a["tr_px"], a["tr_vol"], flat_from, QMAX, TICK, MAX_QUOTE_AGE_S)
        for s in acc:
            gm = masks[s] if s != "D" else np.zeros(n, np.bool_)
            ft, fs, fp, q, cash = run_d(*args, pb | gm, pa | gm, wd)
            c = fill_costs(fp, fs, lot, "member")["total"].sum() if len(ft) else 0.0
            acc[s] += (cash + q * mark) * lot - c; fills[s] += len(ft)
    complete = no_mark == 0 and bad_age == 0 and mark_age <= MAX_MARK_AGE_S
    period = "development" if ds <= DEV_LAST_DAY else ("test (not used for D2)" if ds <= FREEZE_DATE else "prospective")
    rows = []
    for s, v in acc.items():
        base = s.replace("placebo ", "")
        rows.append({"inst": inst, "date": ds, "period": period, "strategy": s, "net": v, "fills": fills[s],
                     "complete": complete, "options_without_mark": no_mark, "max_terminal_mark_age_s": mark_age,
                     "index_ret_missing_secs": int((~np.isfinite(r1)).sum()), "bad_mark_age": bad_age,
                     **(audit.get(base, {}))})
    return rows, None


def days(select):
    out = []
    for inst, sub in INST.items():
        for d in sorted(glob.glob(os.path.join(BASE, sub, "date=*"))):
            ds = d.split("date=")[-1]
            if (inst, ds) not in EXCLUDE and select(ds):
                out.append((inst, ds))
    return out


def collect(day_list, settings):
    os.makedirs(REPORTS, exist_ok=True)
    rows, skipped = [], []
    for inst, ds in day_list:
        r, why = run_day(inst, ds, settings)
        if r is None:
            skipped.append({"inst": inst, "date": ds, "reason": why}); print(f"  {inst} {ds}  skipped: {why}"); continue
        rows += r
        dn = r[0]["net"]
        print(f"  {inst} {ds}  D {dn / 1e5:8.1f}L  " + "  ".join(f"{x['strategy']} {x['net'] - dn:+,.0f}" for x in r[1:])
              + ("" if r[0]["complete"] else f"  [INCOMPLETE: {r[0]['options_without_mark']} options without a mark, "
                                               f"oldest mark {r[0]['max_terminal_mark_age_s']} s]"))
    return pd.DataFrame(rows), skipped


def git_state():
    """(commit, uncommitted changes) - registration needs a git repo; dirty files are recorded, not hidden."""
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip()
        d = subprocess.check_output(["git", "status", "--porcelain"], cwd=HERE, text=True).strip().splitlines()
        return c, d
    except Exception:
        sys.exit("git commit not found - commit the project first, then register")


def calibrate():
    if os.path.exists(REG):
        sys.exit(f"{REG} already exists - D2 is registered once. Delete it only if you are re-registering openly.")
    settings = {f"J{J}bp_G{G}s": (J, G) for J in GRID_J for G in GRID_G}
    commit, dirty = git_state()
    import strategy_d, queue_model, costs, replay, toxicity_features
    for mod in (strategy_d, queue_model, costs, replay, toxicity_features):     # hash what Python actually imported
        assert os.path.dirname(os.path.abspath(mod.__file__)) == HERE, f"{mod.__name__} imported from {mod.__file__}"
    R, skipped = collect(days(lambda ds: ds <= DEV_LAST_DAY), settings)
    if R.empty:
        sys.exit("no usable development days - nothing registered")
    R.to_csv(os.path.join(REPORTS, "d2_calibration.csv"), index=False)
    C = R[R["complete"]]
    P = C.pivot_table(index=["inst", "date"], columns="strategy", values="net")
    used = {i: sorted(P.xs(i, level=0).index) for i in P.index.get_level_values(0).unique()}
    res = {}
    print("\nDEVELOPMENT days (Rs per day; % of D's pooled loss in brackets)")
    for s in settings:
        pl = "placebo " + s; per = {}
        for inst in INST:
            if inst not in used:
                per[inst] = None; continue
            g = P.xs(inst, level=0); Dsum = g["D"].sum()
            au = C[(C["inst"] == inst) & (C["strategy"] == s)]
            match = float(au["placebo_secs"].sum() / max(au["guard_secs"].sum(), 1))
            pc = (lambda x: float(x / abs(Dsum) * 100)) if Dsum < 0 else (lambda x: float("nan"))
            per[inst] = {"days": len(g), "D_pooled": float(Dsum), "exposure_match": match,
                         "guard_share_of_session": float(au["guard_share"].mean()),
                         "D2_minus_D_per_day": float((g[s] - g["D"]).mean()),
                         "D2_minus_placebo_per_day": float((g[s] - g[pl]).mean()),
                         "placebo_minus_D_per_day": float((g[pl] - g["D"]).mean()),
                         "D2_minus_placebo_pct_of_D_loss": pc((g[s] - g[pl]).sum()),
                         "days_D2_above_D": int((g[s] > g["D"]).sum()),
                         "days_D2_above_placebo": int((g[s] > g[pl]).sum())}
        ok = all(v is not None and v["days"] >= MIN_DEV_DAYS and v["D_pooled"] < 0
                 and v["exposure_match"] >= MIN_EXPOSURE_MATCH
                 and 2 * v["days_D2_above_D"] > v["days"] and 2 * v["days_D2_above_placebo"] > v["days"]
                 and v["D2_minus_D_per_day"] > 0 and v["D2_minus_placebo_per_day"] > 0 for v in per.values())
        score = float(np.mean([v["D2_minus_placebo_pct_of_D_loss"] for v in per.values()])) if ok else float("nan")
        res[s] = {"J_bp": settings[s][0], "G_s": settings[s][1], "eligible": ok, "score_pct_of_D_loss": score, **per}
        print(f"  {s:13s} " + "  ".join(
            f"{i}: D2-D {v['D2_minus_D_per_day'] / 1e5:+.2f}L, D2-placebo {v['D2_minus_placebo_per_day'] / 1e5:+.2f}L "
            f"({v['D2_minus_placebo_pct_of_D_loss']:+.1f}%), beats D {v['days_D2_above_D']}/{v['days']}, "
            f"beats placebo {v['days_D2_above_placebo']}/{v['days']}, guarded {v['guard_share_of_session']:.1%} of "
            f"session, placebo exposure {v['exposure_match']:.0%}" if v else f"{i}: no complete days"
            for i, v in per.items()) + ("   ELIGIBLE" if ok else "   (not eligible)"))
    elig = {s: v for s, v in res.items() if v["eligible"]}
    best = max(elig, key=lambda s: elig[s]["score_pct_of_D_loss"]) if elig else None
    reg = {"name": "D2 = frozen D + index-jump guard", "registered_on": FREEZE_DATE,
           "rule": "pull both sides of every option for seconds t+1..t+G after any second t with |index 1 s log return| >= J bp",
           "selected": best, "params": res[best] if best else None, "grid": res,
           "placebo": f"every guard episode moved {PLACEBO_SHIFT_S} s later (earlier if past the session end), no wrap",
           "selection_note": f"best of {len(settings)} settings on development days - selection flatters it",
           "development_days_used": {i: v for i, v in used.items()},
           "development_days_incomplete": R.loc[~R["complete"], ["inst", "date"]].drop_duplicates().values.tolist(),
           "development_days_skipped": skipped,
           "evaluation_days": f"complete days after {FREEZE_DATE} only",
           "success_criterion": "per instrument: D2 pooled Rs > D and > placebo, AND D2 > D on at least half of the "
                                "complete days; placebo exposure on the prospective days must be >= min_exposure_match "
                                "(else INVALID COMPARISON); overall SUCCESS only if every instrument has data and passes",
           "placebo_note": "a shifted-time control: moved episodes keep count and length unless they overlap or do not "
                           "fit; placebo intervals are NOT guaranteed jump-free",
           "git_commit_at_registration": commit, "uncommitted_files_at_registration": dirty,
           "per_day_exposure": R[R["strategy"].isin(list(settings))][["inst", "date", "strategy", "complete",
                                "jump_secs", "guard_secs", "placebo_secs", "guard_episodes", "placebo_episodes"]
                                ].to_dict("records"),
           "min_exposure_match": MIN_EXPOSURE_MATCH, "sha256": hashes()}
    os.makedirs(os.path.dirname(REG), exist_ok=True)
    with open(REG, "w") as f:
        json.dump(reg, f, indent=2, default=str)
    if best:
        print(f"\nREGISTERED D2 = {best}  (J = {res[best]['J_bp']} bp, G = {res[best]['G_s']} s). Saved {REG}")
    else:
        print(f"\nNo setting beat both D and its placebo on both instruments - NO D2 registered (recorded in {REG}).")
    print("Now commit and tag: git add -A; git commit -m \"Pre-register D2 jump guard\"; git tag d2-prereg; git push; git push --tags")


def evaluate():
    reg = json.load(open(REG))
    now = hashes()
    changed = [k for k, v in reg["sha256"].items() if now.get(k) != v]
    if changed:
        sys.exit(f"changed since registration: {changed} - evaluation refused")
    if not reg["selected"]:
        sys.exit("no D2 was registered - nothing to evaluate")
    s = reg["selected"]; J, G = reg["params"]["J_bp"], reg["params"]["G_s"]; pl = "placebo " + s
    R, skipped = collect(days(lambda ds: ds > FREEZE_DATE), {s: (J, G)})
    if R.empty:
        print("no prospective days yet"); return
    R.to_csv(os.path.join(REPORTS, "d2_evaluation.csv"), index=False)
    pd.DataFrame(skipped, columns=["inst", "date", "reason"]).to_csv(os.path.join(REPORTS, "d2_evaluation_skipped.csv"), index=False)
    for (i, d) in R.loc[~R["complete"], ["inst", "date"]].drop_duplicates().values:
        print(f"  not used (incomplete log): {i} {d}")
    P = R[R["complete"]].pivot_table(index=["inst", "date"], columns="strategy", values="net")
    print(f"\nPROSPECTIVE days after {FREEZE_DATE}: registered D2 = {s} vs frozen D and its placebo")
    status = {}
    for inst in INST:
        if P.empty or inst not in P.index.get_level_values(0):
            status[inst] = "INCOMPLETE"; print(f"  {inst:9s} no complete days -> INCOMPLETE"); continue
        g = P.xs(inst, level=0); k, n = int((g[s] > g["D"]).sum()), len(g)
        au = R[R["complete"] & (R["inst"] == inst) & (R["strategy"] == s)]
        match = au["placebo_secs"].sum() / max(au["guard_secs"].sum(), 1)
        win = g[s].sum() > g["D"].sum() and g[s].sum() > g[pl].sum() and 2 * k >= n
        status[inst] = ("INVALID COMPARISON" if match < MIN_EXPOSURE_MATCH else "SUCCESS" if win else "FAILED")
        print(f"  {inst:9s} placebo exposure {match:.0%} of the guard's seconds (minimum {MIN_EXPOSURE_MATCH:.0%})")
        print(f"  {inst:9s} {n} days: D2 > D on {k}/{n}; pooled D2-D {(g[s].sum() - g['D'].sum()) / 1e5:+.1f}L, "
              f"D2-placebo {(g[s].sum() - g[pl].sum()) / 1e5:+.1f}L  ->  {status[inst]}")
    overall = "INVALID COMPARISON" if "INVALID COMPARISON" in status.values() else \
        "INCOMPLETE" if "INCOMPLETE" in status.values() else ("SUCCESS" if all(v == "SUCCESS" for v in status.values()) else "FAILED")
    print(f"OVERALL: {overall}  (criterion fixed on {FREEZE_DATE}; skipped days: {len(skipped)})")


if __name__ == "__main__":
    t0 = time.time()
    self_test()
    evaluate() if len(sys.argv) > 1 and sys.argv[1] == "evaluate" else calibrate()
    print(f"({time.time() - t0:.0f} s)")
