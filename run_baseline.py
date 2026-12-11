
import json
from pathlib import Path

import pandas as pd

from fractal.core.base import Observation
from fractal.core.entities import UniswapV3LPGlobalState

from fractal.strategies.tau_reset_strategy import (
    TauResetParams,
    TauResetStrategy,
)


# 1. Параметры

DATA_PATH = Path("data/eth_usdc_prepared.csv")
RESULTS_DIR = Path("results")

START_TIME = pd.Timestamp("2025-05-01 00:00:00", tz="UTC")
END_TIME = pd.Timestamp("2025-06-01 00:00:00", tz="UTC")

# Uniswap V3 USDC/WETH 0.3% pool
TOKEN0_DECIMALS = 6       # USDC
TOKEN1_DECIMALS = 18      # WETH
TICK_SPACING = 60

TAU = 90
INITIAL_BALANCE = 1_000_000.0

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Загружаем данные

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
df.index = pd.to_datetime(df.index, utc=True)
df = df.sort_index()

required_columns = [
    "tvl",
    "volume",
    "fees",
    "liquidity",
    "price",
    "fee_growth0",
    "fee_growth1",
    "price_eth_usd",
]

missing_columns = [col for col in required_columns if col not in df.columns]

if missing_columns:
    raise ValueError(f"Missing columns: {missing_columns}")

df = df.loc[START_TIME:END_TIME].copy()

if df.empty:
    raise ValueError("No observations in the selected period.")

if df.index.has_duplicates:
    raise ValueError("Duplicate timestamps found.")

if df[required_columns].isna().any().any():
    raise ValueError(
        "NaN values found in required columns. "
        "Check the prepared dataset before running."
    )

if (df["price_eth_usd"] <= 0).any():
    raise ValueError("ETH/USD price must be positive.")

if (df["liquidity"] < 0).any():
    raise ValueError("Pool liquidity cannot be negative.")

# 3. Собираем наблюдения

observations = []

for timestamp, row in df.iterrows():

    price = float(row["price_eth_usd"])
    state = UniswapV3LPGlobalState(price=price, tvl=float(row["tvl"]), volume=float(row["volume"]), fees=float(row["fees"]), 
                                   liquidity=float(row["liquidity"]), fee_growth0=float(row["fee_growth0"]), fee_growth1=float(row["fee_growth1"]),)

    observations.append(Observation(timestamp=timestamp.to_pydatetime(), states={"UNISWAP_V3": state},))

print(f"Observations: {len(observations)}")
print(f"Period: {df.index.min()} — {df.index.max()}")
print(f"ETH/USD initial price: {df['price_eth_usd'].iloc[0]:.2f}")
print(f"ETH/USD final price: {df['price_eth_usd'].iloc[-1]:.2f}")


expected_hours = pd.date_range(start=df.index.min(), end=df.index.max(), freq="h",)
missing_hours = expected_hours.difference(df.index)

print(f"Missing hourly timestamps: {len(missing_hours)}")

# 4. Конфигурация стратегии

params = TauResetParams(TAU=TAU, INITIAL_BALANCE=INITIAL_BALANCE,)

strategy = TauResetStrategy(
    params=params,
    debug=True,
    token0_decimals=6,
    token1_decimals=18,
    tick_spacing=60,

    pool_fee_rate=0.003,
    slippage_pct=0.001,
    fee_model="auto",

    gas_cost_per_mint=10.0,
    gas_cost_per_burn=10.0,
    gas_cost_per_collect=5.0,
)

# 5. БэкТест

print("\nStarting Tau-Reset baseline backtest...")

result = strategy.run(observations)

print("\nBacktest completed.")

# 6. Сохранение результатов

metrics = result.get_default_metrics()
result_df = result.to_dataframe()

results_path = RESULTS_DIR / "tau_reset_baseline.csv"
metrics_path = RESULTS_DIR / "tau_reset_baseline_metrics.json"

result_df.to_csv(results_path)

with open(metrics_path, "w", encoding="utf-8") as f:
    json.dump(metrics, f, ensure_ascii=False, indent=2, default=str,)

print("\nDefault metrics:")
print(metrics)

print(f"\nResults saved to: {results_path}")
print(f"Metrics saved to: {metrics_path}")

print("\nResult columns:")
print(result_df.columns.tolist())

print("\nLast observations:")
print(result_df.tail())
