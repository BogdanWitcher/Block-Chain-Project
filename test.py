
import pandas as pd
import numpy as np

FILES = {
    "Baseline": "results/tau_reset_baseline.csv",
    "Adaptive v2": "results/adaptive_tau_reset_v2.csv",
}

for name, path in FILES.items():
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    price = df["UNISWAP_V3_price"]
    lower = df["UNISWAP_V3_price_lower"]
    upper = df["UNISWAP_V3_price_upper"]
    balance = df["net_balance"]

    changed = (
        lower.ne(lower.shift())
        | upper.ne(upper.shift())
    )

    rebalances = int(changed.iloc[1:].sum())

    # Не учитываем строки без открытого диапазона.
    valid_range = (lower > 0) & (upper > lower)

    outside = (
        ((price < lower) | (price > upper))
        & valid_range
    )

    width = np.log(upper[valid_range] / lower[valid_range]) / 2
    returns = balance.pct_change().dropna()

    print(f"\n{'=' * 55}")
    print(f"===== {name} =====")
    print(f"First timestamp: {df['timestamp'].min()}")
    print(f"Last timestamp:  {df['timestamp'].max()}")
    print(f"Rows: {len(df)}")
    print(f"Rebalances: {rebalances}")
    print(f"Time outside range: {outside[valid_range].mean() * 100:.2f}%")
    print(f"Mean half-width: {width.mean():.4f}")
    print(f"Min half-width: {width.min():.4f}")
    print(f"Max half-width: {width.max():.4f}")
    print(f"Initial balance: {balance.iloc[0]:.2f}")
    print(f"Final balance: {balance.iloc[-1]:.2f}")
    print(f"Minimum balance: {balance.min():.2f}")
    print(f"Maximum balance: {balance.max():.2f}")
    print(f"Mean hourly return: {returns.mean():.6f}")

    if name == "Adaptive v2":
        events = df.loc[changed, [
            "timestamp",
            "UNISWAP_V3_price",
            "UNISWAP_V3_price_lower",
            "UNISWAP_V3_price_upper",
            "UNISWAP_V3_cash",
            "net_balance",
        ]].copy()

        events["balance_change"] = balance.diff().loc[events.index]

        print("\n===== REBALANCE EVENTS =====")
        print(events.to_string(index=False))

        # Находим самый большой часовой убыток.
        hourly_change = balance.diff()
        worst_idx = hourly_change.idxmin()

        start_idx = max(0, worst_idx - 12)
        end_idx = min(len(df), worst_idx + 13)

        cols = [
            "timestamp",
            "UNISWAP_V3_price",
            "UNISWAP_V3_price_lower",
            "UNISWAP_V3_price_upper",
            "UNISWAP_V3_token0_amount",
            "UNISWAP_V3_token1_amount",
            "UNISWAP_V3_cash",
            "net_balance",
        ]

        print("\n===== LARGEST HOURLY LOSS: MARKET CONTEXT =====")
        print(df.loc[start_idx:end_idx - 1, cols].to_string(index=False))
