# SENTINEL Core Engine — Daily Schedule v3 (Oct 6 – Oct 31, 2026)

Revised Oct 5, 2026. Deadline unchanged: **Oct 31**. Adds the replay engine, spread model, toxicity validation, live shadow mode, measured latency, an expiry-day study and professional packaging. Moves the model freeze to **Oct 16** so the live shadow test collects **11 trading days** instead of 4.

## Status as of Oct 5 (done, committed to GitHub `sentinel-core/main`)

- Data infrastructure: EC2 MBP-5 logger, cleaning, token map, 1-year Dhan history (cleaned through Sep 25)
- Sec 2.1: baseline GLFT, validated on real data
- Sec 2.2: Greeks-aware GLFT **complete and frozen** — R_i = BS_i − λ_Δ·Δ·δ_i − λ_Γ·Γ·γ_i − λ_V·V·ν_i (spec sign error corrected); all λ's derived from one risk aversion γ; calibrated (σ_u 0.091, ξ 0.46, half-spread ₹0.20, lot 65, τ_h ≥ 1.3 s); all derivation checks pass

## The result this schedule is built to produce

> "A toxicity signal built from order flow predicts adverse selection on NSE NIFTY options (monotonic across deciles). Toxicity-aware quoting cuts markout losses by X% versus GLFT, holds under pessimistic queue and measured-latency assumptions, and was confirmed over 11 trading days of live shadow quoting."

### Hero figures (every day's work feeds one of these)

1. **Markout curves** — average P&L per fill at +100ms … +5min, one line per strategy
2. **Toxicity staircase** — fills split into 10 toxicity buckets vs subsequent markout
3. **Ablation waterfall** — what each layer adds: fixed spread → GLFT → Greeks-GLFT → + toxicity
4. **Robustness grid** — result under optimistic / realistic / pessimistic queue × measured latency
5. **Expiry-day profile** — adverse selection by hour, expiry Tuesday vs ordinary days
6. **Live vs backtest** — shadow-mode daily results against the backtest prediction

### The four strategies compared everywhere

| | Strategy | What it adds |
|---|---|---|
| A | Fixed spread | Naive baseline |
| B | GLFT | Inventory-aware price and optimal spread |
| C | Greeks-GLFT | Portfolio Δ/Γ/Vega instead of scalar inventory (Sec 2.2) |
| D | SENTINEL | C + toxicity-conditioned width and skew (Sec 2.3) |

## Week 1 — Pricing core and replay engine

| Date | Task | Output |
|---|---|---|
| Tue Oct 6 | **Morning:** pull and clean EC2 data Sep 26 → Oct 5; script the daily sync. **Main:** IV surface — robust root-finder inversion (Sec 2.5) | Clean data current; `iv.py` |
| Wed Oct 7 | IV surface — SVI fit per expiry, no-arbitrage checks (butterfly, calendar), fallback where strikes are thin (Sec 2.5) | `iv_surface.py`, fit diagnostics |
| Thu Oct 8 | **NEW — Spread model:** estimate fill intensity λ(δ) = A·e^(−κδ) by moneyness bucket from MBP-5; GLFT optimal half-spread from (γ, κ) | `fill_intensity.py`, A and κ table |
| Fri Oct 9 | **NEW — Replay engine v1:** event-driven MBP-5 replay; strategies post quotes each second; strategies A and B running end to end | `replay.py`, first fills |
| Sat Oct 10 | Queue model, 3 scenarios (optimistic / proportional / pessimistic cancellations) + **validate** predicted level depletion against observed (Sec 4.1). **NEW:** measure real EC2 → Kite round-trip latency; feed the distribution into the replay | `queue.py`, error report, latency histogram |
| Sun Oct 11 | NSE cost model — STT, exchange, SEBI, GST, brokerage, stamp duty, each dated and sourced (Sec 4.2). First run of A, B, C → **hero figure 1 v0** | `costs.py`, first markout curves |

## Week 2 — Toxicity, validated before it is used

| Date | Task | Output |
|---|---|---|
| Mon Oct 12 | Toxicity features on the replay: OFI (reuse OFI paper code), HMM stressed-regime probability, IV shock, OI change (Sec 2.3) | `toxicity_features.py` |
| Tue Oct 13 | **NEW — Toxicity validation:** each feature and the combined A(t) vs subsequent markout, in deciles, on development days only. OI-buildup incremental test after controlling for OFI / vol / regime (Sec 2.4) | **Hero figure 2**, OI test |
| Wed Oct 14 | Wire A(t) into quote width and skew → strategy D; calibrate θ on development days (Sec 2.3) | Strategy D |
| Thu Oct 15 | OI keep/drop decision (Sec 2.4); PBO/CSCV and Deflated Sharpe on the toxicity calibration (Sec 4.3) | Selection-risk report |
| Fri Oct 16 | **FREEZE v1** (git tag `v1-frozen`). **NEW — Shadow mode on EC2:** strategy D quotes the live feed (no orders sent), logs would-be fills and markouts, writes a daily report and updates a public results page. Benchmark quote computation time (µs) | Live shadow running from today |

## Week 3 — Adversary and risk (shadow mode collecting every trading day)

| Date | Task | Output |
|---|---|---|
| Sat Oct 17 | Red-team: design one strong, interpretable informed-trader attacker (Sec 5) | `redteam.py` |
| Sun Oct 18 | Red-team: calibrate on development-period worst-adverse-selection windows (Sec 5) | Calibrated attacker |
| Mon Oct 19 | Red-team: evaluate A–D on the untouched period, anti-circularity split (Sec 5) | Attack results |
| Tue Oct 20 | Risk controls: Δ/Γ/Vega limits, notional limits, max quoted strikes, **NEW:** futures delta-hedge rule (Sec 6) | `risk.py` |
| Wed Oct 21 | Ops controls: daily loss limit, dead-man switch, order-rate circuit breaker, panic-flatten, immutable event log — also enabled in shadow mode (Sec 6) | `controls.py` |

## Week 4 — Validation and the headline numbers

| Date | Task | Output |
|---|---|---|
| Thu Oct 22 | Full markout / P&L decomposition at 100ms, 500ms, 1s, 5s, 30s, 1min, 5min (Sec 7.1). **Ablation A → B → C → D** with day-block bootstrap confidence intervals, under all 3 queue scenarios | **Hero figures 1, 3, 4** |
| Fri Oct 23 | **NEW — Expiry-day study:** adverse selection by hour on expiry Tuesdays vs ordinary days, and how D adapts. Regime-transfer tests: low → high vol, ordinary → expiry, ordinary → event (Sec 7.2) | **Hero figure 5** |
| Sat Oct 24 | Failure-mode map — IV shocks, depth collapse, stale feed, queue error, Greek-limit proximity, expiry gamma, toxicity misclassification (Sec 7.3) | Failure-mode table |
| Sun Oct 25 | **Buffer** — absorbs one slip | — |
| Mon Oct 26 | Audit write-up against Sec 9 (corrected claims) and Sec 10 (limitations); SEBI retail-algo circular review (Sec 8) | Audit section |
| Tue Oct 27 | **Packaging:** README with hero figure and one-sentence result at the top; one command rebuilds every figure from raw data; tests pass from a clean clone | Public-ready repo |
| Wed Oct 28 | Paper draft — methods, data, results | Draft |
| Thu Oct 29 | Paper — limitations, robustness, figures final; 1-page project summary | Near-final paper |
| Fri Oct 30 | **Prospective report:** shadow-mode results Oct 16 – Oct 30 (11 trading days) vs backtest prediction, no tuning on these days (Sec 7.4) | **Hero figure 6** |
| Sat Oct 31 | 3-minute demo video of live shadow mode; SSRN submission; resume and LinkedIn update (Sec 11) | Shipped |

## Rules, no exceptions

- The MBP-5 logger runs every trading day; verify it and the daily sync each morning before 09:15.
- Shadow mode runs every trading day from Oct 16; check its daily report each evening.
- Every day ends with a git commit and push. No day closes with uncommitted work.
- Nothing is tuned after the Oct 16 freeze. Prospective days are evaluated, never fitted.
- Toxicity is only wired into quoting after it predicts markouts on its own (Oct 13).
- A day that slips rolls into the next; the Oct 25 buffer absorbs one slip. A second slip cuts, in this order: the OI-buildup test (Sec 2.4), then the event-regime transfer test — never the shadow run or the ablation.
- Sections 17–32 (Hawkes-HJB Extension) are not touched until Oct 31 is done.
