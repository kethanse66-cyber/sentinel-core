import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import norm


def black_scholes_greeks(s, k, t, sigma, r=0.065, option_type="call"):
    """s=spot, k=strike, t=years to expiry, sigma=IV as decimal, r=risk-free rate"""
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * t) / (sigma * np.sqrt(t))
    d2 = d1 - sigma * np.sqrt(t)
    if option_type == "call":
        delta = norm.cdf(d1)
    else:
        delta = norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (s * sigma * np.sqrt(t))
    vega = s * norm.pdf(d1) * np.sqrt(t) / 100  # per 1% vol move
    return {"delta": delta, "gamma": gamma, "vega": vega}


def add_greeks_to_file(filepath, option_type):
    df = pd.read_parquet(filepath)

    before = len(df)
    df = df[df["iv"] > 0].copy()
    print(f"dropped {before - len(df)} zero-IV rows")

    df["dow"] = df["timestamp"].dt.dayofweek  # Monday=0 ... Tuesday=1
    days_to_tue = (1 - df["dow"]) % 7
    days_to_tue = days_to_tue.replace(0, 7)
    df["expiry_date"] = (
        df["timestamp"].dt.normalize() + pd.to_timedelta(days_to_tue, unit="D")
    ) + pd.Timedelta(hours=15, minutes=30)

    df["t_years"] = (df["expiry_date"] - df["timestamp"]).dt.total_seconds() / (365 * 24 * 3600)
    df["t_years"] = df["t_years"].clip(lower=1 / 365 / 24)

    greeks = df.apply(
        lambda row: black_scholes_greeks(
            s=row["spot"], k=row["strike"], t=row["t_years"],
            sigma=row["iv"] / 100, option_type=option_type
        ),
        axis=1,
    )
    df["delta"] = greeks.apply(lambda g: g["delta"])
    df["gamma"] = greeks.apply(lambda g: g["gamma"])
    df["vega"] = greeks.apply(lambda g: g["vega"])
    return df


if __name__ == "__main__":
    print("=== Single-point sanity check ===")
    g = black_scholes_greeks(s=23247, k=23200, t=5 / 365, sigma=0.14, option_type="call")
    print(g)

    print("\n=== Applying to real Dhan ATM call data ===")
    df = add_greeks_to_file(r"C:\quant-data\sentinel\dhan\nifty_ATM_call_1y.parquet", "call")
    print(df[["timestamp", "spot", "strike", "iv", "t_years", "delta", "gamma", "vega"]].head(10))