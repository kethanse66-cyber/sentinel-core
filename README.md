# SENTINEL

Market making in NIFTY and BANKNIFTY weekly options, and why it mostly loses money to people who know more than you.

Kethan S E, Sep–Oct 2026

## What this is

I wanted to know whether a market maker quoting NSE index options with ordinary infrastructure (a cloud server and a retail broker feed, nothing co-located) can survive informed flow. So I logged the order book myself, five levels deep, for 36 options around the money on each index, and built a replay that simulates quoting one lot at the best bid and ask with a realistic queue.

The answer turned out to be fairly clear. The naive quoter gets picked off badly. Two simple defences, frozen before I looked at any test data, cut the loss by roughly half on NIFTY and a quarter on BANKNIFTY on every test day. They don't make it profitable, and about half of what they're worth disappears if they react one second late.

## Results on the test days

The strategy and its risk limits were frozen on Oct 15. Everything from Oct 16 onwards is test data that played no part in designing anything.

| | Test days | D beat T0 | Loss cut vs T0 | 95% interval | What development days predicted |
|---|---|---|---|---|---|
| NIFTY | 4 | 4 of 4 | 46% | 44–47% | 40% |
| BANKNIFTY | 3 | 3 of 3 | 24% | 21–26% | 20% |

T0 is the plain quoter: one lot on each side at the touch, joining the back of the queue. D is T0 plus the two rules described below. P&L is after NSE costs at member rates, with leftover inventory marked at the last mid.

A few honest caveats. One BANKNIFTY test day (Oct 22) is left out because my logger died around 11:20 that morning. With only three or four days the sign test can't reach significance yet (p = 0.06 for NIFTY, 0.125 for BANKNIFTY), which is why the strategy is now running live in shadow mode and those days get added to the same test. And both strategies still lose: on NIFTY, D loses about ₹69 L a day against T0's ₹128 L, quoting one lot on each of 36 options. D loses less. It does not make money.

## What I found along the way

**The spread doesn't pay for the information.** The gross spread is about ₹12 per lot per fill and costs take about ₹11 of it. Meanwhile the price moves against the fill by about ₹32 per lot on NIFTY development days and ₹37–68 on the test days, and almost all of that happens within the first second.

**The danger is visible, but only briefly.** Two signals predict bad fills. The first is stale lag: how far the index has moved since this option's quote last changed, times its delta. The second is the probability of a stressed regime from a two-state HMM, trained on a year of minute data from before my sample and run as a causal filter so it never sees the future.

**Strategy D** uses them directly. If the stale lag on one side is ₹10 per lot or more, pull that side. If the stressed probability is 0.5 or more, quote two ticks wider. I picked this setting as the best of 20 on development days, so I also checked how much that selection flatters it (`selection_risk.py`).

**Every piece helps, the stale-quote rule most of all.** I ran a 2×2×2 ablation: inventory skew, the toxicity rules, and portfolio risk limits. Each one improved P&L on every day. The toxicity rules were worth about ₹23.8 L a day on NIFTY, the risk limits ₹8.5 L, the skew ₹3.4 L. Together they add up to less than the sum, because they overlap.

**A red team.** I built a fake informed trader with one second of foresight, tuned only on early development days, to match the worst windows I'd actually seen. D beat T0 on all 10 check days against every version of him. It mostly wins by quoting less, though, not by dodging him.

**Where D still fails.** The worst 5% of minutes carry 20–27% of all losses. They're mostly minutes where the index jumps (35–44% of them, against 3–4% normally), and they bunch up at the open. The widening is already switched on in nearly all of them. The stale rule stays quiet for most of the losing fills because the option reprices inside the same second, before a once-a-second signal can see any lag.

**Speed is half the edge.** If I delay D's reactions by one second, its benefit on NIFTY drops from 46% to 23% (BANKNIFTY 24% to 19%). It still beats T0 on every day at 1, 2 and 5 seconds of delay, but the gap halves.

**It can't actually run on a retail connection.** I replayed a loss halt, a dead-man switch and the broker's order limits on top of the risk layer. The strategy wants around 830,000 order actions a day; a retail API allows 5,000. Squeezed into that budget it only gets about 1,000 fills a day on NIFTY and loses around ₹14,000 a day instead of ₹36 L, which says more about how little it gets to trade than about any edge. This is a research design, not something I could switch on tomorrow.

## How I tried to keep myself honest

I split development (up to Oct 15) and test (from Oct 16) before building D, froze D and its risk layer before the first test day, and haven't touched them since. The daily report printed the development-day prediction (40% and 20%) before any test day was replayed.

The live shadow runs the same frozen code on the real feed, and I checked that it reproduces the backtest exactly on real days: on NIFTY for Oct 15 that's 108,658 fills, all matching (`shadow_check.py`, plus the tests in `test_shadow_offline.py` and `test_live_engine.py`).

The next idea, D2, adds a guard: after any second in which the index moves 1.5 bp or more, pull every quote for 60 seconds. I picked it from six settings on development days only, and each setting was compared with a placebo that pulls quotes for the same length of time but at the wrong moments. D2 beat D on every development day and beat its placebo on 15 of 18 NIFTY days and 12 of 14 BANKNIFTY days. Most of the gain is just from quoting less; the timing itself is worth about ₹1.6 L a day on NIFTY and ₹3.0 L on BANKNIFTY, and it was the setting that pulls the most, so the selection flatters it. It's frozen with a hash of the code and a git tag (`d2-prereg`) and only gets judged on days after Oct 24 (`d2_jumpguard.py`).

Days with incomplete logs are found automatically (if any option's last quote is more than ten minutes old at the close) rather than picked by hand.

## Limitations

- One lot only. Queue position is modelled, not observed; `robustness_d.py` repeats the main result under optimistic and pessimistic queue assumptions.
- Unless stated otherwise, pulls are assumed to be instant.
- A bad markout is a proxy for informed trading. Jumps and volatility produce them too.
- Very few test days. Days are treated as independent, and NIFTY and BANKNIFTY obviously share a market.
- The data is my own Kite WebSocket feed, not exchange tick data. I measured its delay separately in `feed_latency.py`.

## Running it

The logger runs on an EC2 instance and writes raw MBP-5 parquet. Each evening `run_shadow.ps1` runs the chain for any new day:

```
daily_pipeline.py      clean data and token map
build_iv.py            1-minute implied vols (parity forward, Black-76)
toxicity_features.py   per-option, per-second signals
regime_hmm.py          stressed-regime probability
shadow_daily.py        T0 vs D report for the day
```

The live shadow is `shadow_live.py`, started on the server by `run_shadow.sh`, with every parameter frozen in `config/live_params.json` (written by `export_live_params.py`).

## Where things are

Everything is in `src/`, and each script opens with a short note on what question it answers and what it writes to `reports/`.

| | |
|---|---|
| Data and IV | `build_iv.py`, `iv.py`, `iv_surface.py`, `feed_latency.py` |
| Replay | `replay.py`, `queue_model.py`, `costs.py`, `fill_intensity.py` |
| Where the money goes | `money_map.py`, `speed_test.py`, `speed_figure.py`, `reprice_speed.py`, `stale_taker.py`, `vrp_test.py` |
| Signals | `toxicity_features.py`, `toxicity_validation.py`, `regime_hmm.py` |
| Strategy D | `strategy_d.py`, `selection_risk.py`, `robustness_d.py`, `strategy_dl.py`, `strategy_otm.py` |
| Risk and operations | `risk_exposure.py`, `risk.py`, `controls.py`, `ablation.py` |
| Stress tests | `redteam_target.py`, `redteam_sniper.py`, `redteam_eval.py`, `expiry_study.py`, `failure_modes.py`, `latency_stress.py` |
| Out of sample | `shadow_daily.py`, `test_stats.py`, `d2_jumpguard.py` |
| Live shadow | `shadow_live.py`, `live_engine.py`, `live_features.py`, `export_live_params.py`, `shadow_check.py` |
| Tests | `test_live_engine.py`, `test_shadow_offline.py`, `test_shadow_feed.py` |
