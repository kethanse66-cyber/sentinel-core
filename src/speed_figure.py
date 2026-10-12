"""SENTINEL - "What is speed worth?" figure from speed_test.csv (quote at the touch, T0, after costs).

One line per index: Rs per lot per fill after NSE costs vs the reaction delay of the quoting loop.
Output: E:\\sentinel\\reports\\speed_value.png
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from replay import REPORTS

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COLOR = {"nifty": "#2a78d6", "banknifty": "#eb6834"}          # categorical slots 1 and 2
NAME = {"nifty": "NIFTY", "banknifty": "BANKNIFTY"}
STRAT = "T0"


def main():
    path = os.path.join(REPORTS, "speed_test.csv")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found - run speed_test.py first")
    S = pd.read_csv(path)
    need = {"inst", "strategy", "latency_s", "net_60s_rs_per_fill"}
    if not need <= set(S.columns):
        raise SystemExit(f"speed_test.csv is missing columns: {sorted(need - set(S.columns))}")
    S = S[(S["strategy"] == STRAT) & S["net_60s_rs_per_fill"].notna()]
    if S.empty:
        raise SystemExit(f"no {STRAT} rows in speed_test.csv")
    for inst, g in S.groupby("inst"):
        missing = sorted({0, 1, 2, 3, 5} - set(g["latency_s"].astype(int)))
        if missing:
            print(f"warning: {inst} has no result for delays {missing} s")
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.annotate("break-even", (5.6, 0), textcoords="offset points", xytext=(0, 3),
                color=INK2, fontsize=8.5, va="bottom", ha="right")
    for inst, g in S.groupby("inst"):
        g = g.sort_values("latency_s")
        x, y = g["latency_s"].values, g["net_60s_rs_per_fill"].values
        ax.plot(x, y, color=COLOR[inst], lw=2, marker="o", ms=6, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=NAME[inst])
        ax.text(x[-1] + 0.12, y[-1], f"{NAME[inst]}  {y[-1]:+.0f}", color=INK, fontsize=9, va="center")
        for L in (0, 1):
            row = g[g["latency_s"] == L]
            if len(row):
                v = row["net_60s_rs_per_fill"].iloc[0]
                up = (inst == "nifty") == (L == 1)        # keep the two labels on opposite sides
                left = L == 0 and not up                  # the falling line runs down-right from 0 s
                ax.annotate(f"{v:+.0f}", (L, v), textcoords="offset points",
                            xytext=(-9 if left else 9, 7 if up else -13),
                            ha="right" if left else "left", fontsize=9, color=INK)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.22)                   # headroom so the notes sit above the data
    top = ax.get_ylim()[1]
    ax.axvline(1, color=GRID, lw=6, zorder=0)
    ax.text(1.08, top, "replay's quoting loop (1 s)", color=INK2, fontsize=8.5, ha="left", va="top")
    ax.text(0, top, "best case\n(faster than possible)", color=INK2, fontsize=8, ha="center", va="top")
    ax.set_xticks([0, 1, 2, 3, 5])
    ax.set_xticklabels(["0 s", "1 s", "2 s", "3 s", "5 s"])
    ax.set_xlim(-0.4, 5.9)
    ax.set_xlabel("Reaction delay of the quoting loop", color=INK2)
    ax.set_ylabel("Rs per lot per fill, after NSE costs", color=INK2)
    ax.set_title("What is speed worth? Same strategy and data, only the reaction delay changes",
                 color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, loc="lower left", fontsize=9, labelcolor=INK)
    fig.text(0.01, 0.01, f"Quote at the best bid/ask ({STRAT}); OPTIMISTIC fills (first in queue) - a benchmark: read the slope, not the exact levels.\n"
             f"Each delay is a full re-simulation (speed_test.py). 60 s markout; costs: STT, exchange, stamp, SEBI, GST.",
             color=INK2, fontsize=7.2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = os.path.join(REPORTS, "speed_value.png")
    fig.savefig(out, facecolor=SURFACE)
    print("Saved", out)


if __name__ == "__main__":
    main()
