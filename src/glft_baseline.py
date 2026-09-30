import numpy as np
import pandas as pd
from pathlib import Path


def reservation_price(s, q, gamma, sigma, T_minus_t):
    """GLFT baseline reservation price. Sec 2.1 of spec."""
    return s - q * gamma * sigma**2 * T_minus_t


def load_spot(date):
    """Load one day's spot ticks (token 256265) from cleaned logger data."""
    files = sorted((Path(r"C:\quant-data\sentinel\clean") / f"date={date}").glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    spot = df[df["instrument_token"] == 256265].copy()
    spot["recv"] = pd.to_datetime(spot["recv"])
    spot = spot.sort_values("recv").reset_index(drop=True)
    return spot[["recv", "last_price"]]


if __name__ == "__main__":
    # --- Step 1: sanity check on synthetic numbers ---
    print("=== Synthetic sanity checks ===")
    print("q=0:  ", reservation_price(s=100, q=0, gamma=0.1, sigma=0.02, T_minus_t=1))
    print("q=50: ", reservation_price(s=100, q=50, gamma=0.1, sigma=0.02, T_minus_t=1))
    print("q=-50:", reservation_price(s=100, q=-50, gamma=0.1, sigma=0.02, T_minus_t=1))
    print("q=100:", reservation_price(s=100, q=100, gamma=0.1, sigma=0.02, T_minus_t=1))

    # --- Step 2: load real data ---
    print("\n=== Real spot data ===")
    spot = load_spot("2026-09-24")
    print("rows:", len(spot))
    print(spot.head(10))

    # --- Step 3: compute tick-level volatility ---
    spot["log_ret"] = np.log(spot["last_price"] / spot["last_price"].shift(1))
    spot["sigma"] = spot["log_ret"].rolling(100).std()
    print("\nrows with valid sigma:", spot["sigma"].notna().sum())

    # --- Step 4: reservation price with q=0 (should equal last_price exactly) ---
    spot["R"] = spot.apply(
        lambda row: reservation_price(row["last_price"], q=0, gamma=0.1, sigma=row["sigma"], T_minus_t=1)
        if pd.notna(row["sigma"]) else None,
        axis=1
    )
    print("\n--- rows 100-110 (past warm-up, q=0) ---")
    print(spot[["recv", "last_price", "sigma", "R"]].iloc[100:110])

    # --- Step 5: scale tick-level sigma to full-day sigma ---
    ticks_per_day = len(spot)
    spot["sigma_daily"] = spot["sigma"] * np.sqrt(ticks_per_day)
    print("\nticks today:", ticks_per_day)
    print("sigma (tick-level) sample:", spot["sigma"].iloc[100])
    print("sigma (scaled to full-day) sample:", spot["sigma_daily"].iloc[100])

    # --- Step 6: reservation price with q=50, using properly-scaled sigma ---
    R_test = reservation_price(
        s=spot["last_price"].iloc[100], q=50, gamma=0.1,
        sigma=spot["sigma_daily"].iloc[100], T_minus_t=1
    )
    print("\nR with q=50, using scaled sigma:", R_test)
    print("market price s:", spot["last_price"].iloc[100])
    print("difference (s - R):", spot["last_price"].iloc[100] - R_test)