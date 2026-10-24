"""SENTINEL live shadow - freeze everything the live runner needs into one file: E:\\sentinel\\config\\live_params.json

Run once on the PC (it re-trains nothing new: same Dhan history, same TRAIN_END, same random_state as regime_hmm.py,
so the HMM is the one D was frozen with). Copy the JSON to EC2 next to shadow_live.py.
Contents per instrument:
  hmm          startprob, transmat, means, diagonal variances, stressed state, the TRAINING rank tables
               (sorted absret and rv_5m), and which instrument's history it came from
  risk         frozen Oct 20 limits: delta 30% / vega 30% of the median day's peak exposure (risk_exposure.csv)
  loss_limit   1.5 x median daily loss of D + risk layer (risk_limits_daily.csv), as in controls.py
  constants    lot, tick, QMAX, MAX_QUOTE_AGE_S, FLATTEN_FROM, D's rule constants, cost rates, Kite limits
Self-check: the exported HMM's log-likelihoods must equal hmmlearn's on the training sample.
"""
import json, os
import numpy as np
import pandas as pd
from replay import REPORTS, INST, LOT, TICK, QMAX, FLATTEN_FROM, MAX_QUOTE_AGE_S
from regime_hmm import load_dhan, train, rank_normal, FEATS, TRAIN_END
from robustness_d import STALE_RS, STRESS_P, STRESS_W
from controls import cost_rates, KITE, LOSS_X, DM_FRAC, RISK_D, RISK_V

OUT = r"E:\sentinel\config\live_params.json"
SPOT_TOKEN = {"nifty": 256265, "banknifty": 260105}


def export_hmm(model, st, T, src):
    X = np.column_stack([rank_normal(T[c].values, T[c].values) for c in FEATS])
    var = np.array([np.diag(c) for c in model.covars_])
    ll = -0.5 * np.sum(np.log(2 * np.pi * var[None]) + (X[:, None, :] - model.means_[None]) ** 2 / var[None], axis=2)
    assert np.allclose(ll, model._compute_log_likelihood(X), atol=1e-6), "exported HMM != hmmlearn"
    return {"source": src, "features": FEATS, "startprob": model.startprob_.tolist(), "transmat": model.transmat_.tolist(),
            "means": model.means_.tolist(), "vars": var.tolist(), "stressed": int(st),
            "rank_table": {c: np.sort(T[c].values[~np.isnan(T[c].values)]).tolist() for c in FEATS}}


def main():
    E = pd.read_csv(os.path.join(REPORTS, "risk_exposure.csv"))
    ref = E.groupby("inst")[["max_delta_units", "max_vega_1pt"]].median()
    Rl = pd.read_csv(os.path.join(REPORTS, "risk_limits_daily.csv"))
    base_loss = Rl[Rl["config"] == "delta 30% + vega 30%"].groupby("inst")["net_pnl"].median()
    models = {}
    for inst in INST:
        hist = load_dhan(inst)
        if hist is not None:
            model, st, T, nd = train(hist)
            models[inst] = export_hmm(model, st, T, inst)
            print(f"{inst}: HMM exported from {nd} Dhan days before {TRAIN_END} (self-check passed)")
    c_buy, c_sell = cost_rates()
    out = {"frozen_tag": "v1-frozen", "train_end": TRAIN_END, "instruments": {}}
    for inst in INST:
        hmm = models.get(inst) or models.get("nifty")
        out["instruments"][inst] = {
            "spot_token": SPOT_TOKEN[inst], "lot": LOT[inst], "hmm": hmm,
            "lim_delta": float(RISK_D * ref.loc[inst, "max_delta_units"]),
            "lim_vega": float(RISK_V * ref.loc[inst, "max_vega_1pt"]),
            "loss_limit": float(LOSS_X * abs(base_loss[inst]))}
        print(f"{inst}: HMM from {hmm['source'] if hmm else 'NONE'}, delta limit {out['instruments'][inst]['lim_delta']:.0f}, "
              f"vega limit {out['instruments'][inst]['lim_vega']:.0f}, loss limit Rs {out['instruments'][inst]['loss_limit']:,.0f}")
    out["constants"] = {"tick": TICK, "qmax": QMAX, "max_quote_age_s": MAX_QUOTE_AGE_S, "flatten_from": FLATTEN_FROM,
                        "grid_start": "09:20:00", "grid_end": "15:25:00", "stale_rs": STALE_RS, "stress_p": STRESS_P,
                        "stress_w": STRESS_W, "c_buy": c_buy, "c_sell": c_sell, "kite_limits": list(KITE),
                        "dm_frac": DM_FRAC, "scen": 1}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f)
    print("Saved", OUT, f"({os.path.getsize(OUT) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
