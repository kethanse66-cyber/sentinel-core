"""SENTINEL Oct 15 - selection risk: did choosing the best of 20 strategy-D settings fool us?

Input: E:\\sentinel\\reports\\strategy_d_daily.csv (one row per instrument, day, setting; strategy_d.py). No re-simulation.
Three checks, per instrument (all on development days, nothing re-fitted):
  1. PBO by CSCV (Bailey, Borwein, Lopez de Prado, Zhu 2017): cut the days into S blocks; for every way of choosing
     half the blocks as "in-sample", pick the best setting in-sample and look at its RANK in the other half.
     PBO = share of splits where the in-sample winner falls in the bottom half out of sample.
     PBO near 0 = the choice is robust; near 0.5 or above = the "best" setting was luck.
  2. Deflated Sharpe of the IMPROVEMENT over T0 (D's daily P&L minus T0's daily P&L): is the gain still significant
     after allowing for having tried 19 non-T0 settings? (Bailey & Lopez de Prado 2014). D itself still loses money,
     so we test the improvement, not D's own Sharpe.
  3. Rank stability: Spearman correlation of the 20 settings' ranking in the first vs second half of the days.
Output: E:\\sentinel\\reports\\selection_risk.csv
"""
import itertools, os
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr, skew, kurtosis
from replay import REPORTS

T0 = "stale off | stress off"
S_BLOCKS = 6


def pbo_cscv(M, S=S_BLOCKS):
    """M: days x settings (net P&L). Returns PBO, list of logits, share of splits where the IS winner beats T0 OOS."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    logits, beats_t0 = [], []
    t0_col = list(M.columns).index(T0)
    for comb in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[i] for i in comb])
        oos_idx = np.concatenate([blocks[i] for i in range(S) if i not in comb])
        is_mean = M.values[is_idx].mean(0)
        oos_mean = M.values[oos_idx].mean(0)
        best = int(np.argmax(is_mean))
        rank = (oos_mean < oos_mean[best]).sum() + 0.5 * ((oos_mean == oos_mean[best]).sum() - 1) + 1   # ties: average rank
        w = rank / (N + 1)
        logits.append(np.log(w / (1 - w)))
        beats_t0.append(oos_mean[best] > oos_mean[t0_col])
    logits = np.array(logits)
    return float((logits <= 0).mean()), logits, float(np.mean(beats_t0))


def deflated_sharpe(x, sr_trials):
    """x: daily improvement series of the chosen setting; sr_trials: Sharpe of every tried setting's improvement."""
    T = len(x)
    sr_trials = sr_trials[np.isfinite(sr_trials)]
    if T < 5 or x.std(ddof=1) == 0 or len(sr_trials) < 2:
        return np.nan, np.nan, np.nan
    sr = x.mean() / x.std(ddof=1)
    N = len(sr_trials)
    v = np.var(sr_trials, ddof=1)
    emc = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - emc) * norm.ppf(1 - 1 / N) + emc * norm.ppf(1 - 1 / (N * np.e)))
    g3, g4 = skew(x), kurtosis(x, fisher=False)
    den = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    if not np.isfinite(den) or den <= 0:
        return sr, sr0, np.nan
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(den)
    return sr, sr0, float(norm.cdf(z))


def main():
    D = pd.read_csv(os.path.join(REPORTS, "strategy_d_daily.csv"))
    rows = []
    for inst, g in D.groupby("inst"):
        # panel validation: one row per (date, setting), every setting on every date, no missing P&L
        dup = g.duplicated(["date", "setting"]).sum()
        assert dup == 0, f"{inst}: {dup} duplicate date/setting rows"
        M = g.pivot(index="date", columns="setting", values="net_pnl").sort_index()
        assert T0 in M.columns, f"{inst}: T0 missing"
        assert not M.isna().any().any(), f"{inst}: missing P&L for some date/setting - comparisons would be unfair"
        T, N = M.shape
        blocks = [len(b) for b in np.array_split(np.arange(T), S_BLOCKS)]
        pbo, logits, beat = pbo_cscv(M)
        pbo4, _, _ = pbo_cscv(M, 4)
        best_all = M.mean().idxmax()
        cand = M.drop(columns=T0)
        best = cand.mean().idxmax()                                   # best NON-T0 setting = D
        imp = cand.sub(M[T0], axis=0)                                 # improvement over T0, per day
        sr_trials = (imp.mean() / imp.std(ddof=1)).values
        sr, sr0, dsr = deflated_sharpe(imp[best].values, sr_trials)
        half = T // 2
        h1, h2 = M.iloc[:half].mean(), M.iloc[half:].mean()
        rho = spearmanr(h1, h2)[0] if h1.std() > 0 and h2.std() > 0 else np.nan
        days_better = int((imp[best] > 0).sum())
        print(f"\n===== {inst.upper()}: {T} development days, {N} settings, chosen D = {best} =====")
        if best_all == T0:
            print("NOTE: no setting beats T0 on average - there is no improvement to validate.")
        print(f"   panel complete ({T} days x {N} settings, no gaps); block sizes {blocks}")
        print(f"1. PBO (CSCV, {S_BLOCKS} blocks, {len(logits)} splits): {pbo:.2f}   "
              f"(low = stable choice, >= 0.5 = luck); with 4 blocks: {pbo4:.2f};  in-sample winner beats T0 out of sample "
              f"in {beat * 100:.0f}% of splits")
        print(f"2. D's daily improvement over T0: better on {days_better}/{T} days, Sharpe per day {sr:.2f}; "
              f"luck threshold for {N - 1} tries {sr0:.2f}; deflated Sharpe {dsr:.3f}  (> 0.95 = survives the multiple-testing "
              f"adjustment; approximate - the 19 settings are correlated and days are not independent)")
        print(f"3. rank stability ({M.index[0]}..{M.index[half - 1]} vs {M.index[half]}..{M.index[-1]}): Spearman {rho:+.2f} "
              f"(near +1 = same ranking); winner first half: {h1.idxmax()}, second half: {h2.idxmax()}  (descriptive)")
        rows.append({"inst": inst, "days": T, "settings": N, "chosen": best, "pbo": pbo, "winner_beats_t0_oos": beat,
                     "days_better_than_t0": days_better, "sharpe_improvement": sr, "sharpe_luck_threshold": sr0,
                     "deflated_sharpe_prob": dsr, "rank_spearman_halves": rho, "pbo_4_blocks": pbo4,
                     "t0_is_best": best_all == T0})
    os.makedirs(REPORTS, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(REPORTS, "selection_risk.csv"), index=False)
    print("\nThese are diagnostics of selection risk, not proof D works live. They inherit every assumption of strategy_d.py")
    print("(queue model, instant pulls, mid-marked P&L). These test whether CHOOSING D was robust. D still loses money; the question is only whether its loss")
    print("reduction is real or a lucky pick among 20. Saved", os.path.join(REPORTS, "selection_risk.csv"))


if __name__ == "__main__":
    main()
