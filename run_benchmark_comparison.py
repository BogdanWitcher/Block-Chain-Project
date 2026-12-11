
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. Параметры

DATA_PATH = Path("data/eth_usdc_prepared.csv")
RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"

START_TIME = pd.Timestamp("2025-05-01 00:00:00", tz="UTC")
END_TIME = pd.Timestamp("2025-06-01 00:00:00", tz="UTC")

INITIAL_CAPITAL = 1_000_000.0

# Buy & Hold: 50% ETH + 50% USDC в начальный момент времени.
ETH_WEIGHT = 0.50
USDC_WEIGHT = 1.0 - ETH_WEIGHT

PERIODS_PER_YEAR = 24 * 365

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# 2. Helpers

def load_strategy_balance(path: Path, strategy_name: str) -> pd.Series:
    if not path.exists():
        raise FileNotFoundError(
            f"{strategy_name} results not found: {path}"
        )

    frame = pd.read_csv(path)
    if "timestamp" in frame.columns:
        timestamps = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    else:
        timestamps = pd.to_datetime(frame.iloc[:, 0], utc=True, errors="coerce")

    if "net_balance" in frame.columns:
        balance_column = "net_balance"
    elif "UNISWAP_V3_balance" in frame.columns:
        balance_column = "UNISWAP_V3_balance"
    else:
        raise ValueError(
            f"No portfolio balance column in {path}. "
            f"Available columns: {frame.columns.tolist()}"
        )

    result = pd.DataFrame({
        "timestamp": timestamps, 
        "balance": pd.to_numeric(frame[balance_column], errors="coerce"),
    })

    result = result.dropna()
    result = result.set_index("timestamp").sort_index()
    result = result.loc[START_TIME:END_TIME]

    if result.empty:
        raise ValueError(
            f"No observations for {strategy_name} in selected period."
        )

    if result.index.has_duplicates:
        raise ValueError(
            f"Duplicate timestamps in {strategy_name}."
        )

    series = result["balance"].rename(strategy_name)

    return series

def calculate_metrics(series: pd.Series) -> dict:
    series = series.dropna()

    if len(series) < 2:
        raise ValueError("At least two observations are required.")

    returns = series.pct_change().dropna()
    elapsed_years = ((series.index[-1] - series.index[0]).total_seconds() / (365.25 * 24 * 60 * 60))
    total_return = series.iloc[-1] / series.iloc[0] - 1.0

    if elapsed_years > 0 and series.iloc[-1] > 0:
        annualized_return = ((series.iloc[-1] / series.iloc[0]) ** (1 / elapsed_years) - 1)
    else:
        annualized_return = np.nan

    volatility = returns.std(ddof=1)
    if pd.notna(volatility) and volatility > 0:
        sharpe = (returns.mean() / volatility) * np.sqrt(PERIODS_PER_YEAR)
    else:
        sharpe = np.nan

    drawdown = series / series.cummax() - 1.0

    return {
        "Initial capital": float(series.iloc[0]),
        "Final capital": float(series.iloc[-1]),
        "Net PnL": float(series.iloc[-1] - series.iloc[0]),
        "Total return": float(total_return),
        "Annualized return": float(annualized_return),
        "Sharpe ratio": float(sharpe),
        "Maximum drawdown": float(drawdown.min()),
        "Observations": int(len(series)),
    }

# 3. Загружаем данные

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Data file not found: {DATA_PATH}")

market = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
market.index = pd.to_datetime(market.index, utc=True)
market = market.sort_index()
market = market.loc[START_TIME:END_TIME].copy()

if market.empty:
    raise ValueError("No market observations in selected period.")

if "price_eth_usd" not in market.columns:
    raise ValueError("Missing price_eth_usd column.")

if market.index.has_duplicates:
    raise ValueError("Duplicate market timestamps.")

if market["price_eth_usd"].isna().any():
    raise ValueError("Missing ETH/USD prices.")

if (market["price_eth_usd"] <= 0).any():
    raise ValueError("ETH/USD prices must be positive.")

price = market["price_eth_usd"].astype(float)

print("Market data:")
print(f"  First timestamp: {market.index.min()}")
print(f"  Last timestamp:  {market.index.max()}")
print(f"  Rows:             {len(market)}")

expected = pd.date_range(start=market.index.min(), end=market.index.max(), freq="h",)
missing = expected.difference(market.index)
print(f"  Missing hours:    {len(missing)}")

# 4. BUY & HOLD BENCHMARK

initial_price = float(price.iloc[0])

initial_eth_value = INITIAL_CAPITAL * ETH_WEIGHT
initial_usdc_value = INITIAL_CAPITAL * USDC_WEIGHT

eth_quantity = initial_eth_value / initial_price

buy_hold = (initial_usdc_value + eth_quantity * price).rename("Buy & Hold 50/50")
buy_hold.iloc[0] = INITIAL_CAPITAL

# 5. Загрузка результатов стратегий

baseline = load_strategy_balance(RESULTS_DIR / "tau_reset_baseline.csv", "Tau-Reset Baseline",)
adaptive = load_strategy_balance(RESULTS_DIR / "adaptive_tau_reset_v2.csv", "Adaptive v2",)


# 6. Согласовываем все стратегии

comparison = pd.concat([buy_hold, baseline, adaptive], axis=1, join="inner",).dropna()

if len(comparison) < 2:
    raise ValueError(
        "Not enough common timestamps across strategies. "
        "Check the date range and result files."
    )

normalized = comparison.div(comparison.iloc[0]).mul(INITIAL_CAPITAL)

print("\nCommon comparison period:")
print(f"  First timestamp: {normalized.index[0]}")
print(f"  Last timestamp:  {normalized.index[-1]}")
print(f"  Common rows:     {len(normalized)}")

# 7. Расчитываем метрики

metrics = {}

for name in normalized.columns:
    metrics[name] = calculate_metrics(normalized[name])

summary = pd.DataFrame(metrics).T
summary.to_csv(RESULTS_DIR / "benchmark_comparison_metrics.csv", index=True,)

print("\nBenchmark comparison:")
print(summary.to_string(float_format=lambda x: f"{x:,.6f}"))

# 8. Сохраняем EQUITY CURVES

normalized.to_csv(RESULTS_DIR / "benchmark_comparison_equity.csv")
drawdowns = normalized.div(normalized.cummax()).sub(1.0)
drawdowns.to_csv(RESULTS_DIR / "benchmark_comparison_drawdowns.csv")

# 9. Рисуем EQUITY CURVES

plt.figure(figsize=(12, 6))

for column in normalized.columns:
    plt.plot(normalized.index, normalized[column], label=column)

plt.title("Strategy Equity Curves")
plt.xlabel("Date")
plt.ylabel("Portfolio value (USD)")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "equity_curves.png", dpi=160,)
plt.close()

# 10. Рисуем просадки

plt.figure(figsize=(12, 6))

for column in drawdowns.columns:
    plt.plot(drawdowns.index, drawdowns[column], label=column)

plt.title("Strategy Drawdowns")
plt.xlabel("Date")
plt.ylabel("Drawdown")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(PLOTS_DIR / "drawdowns.png", dpi=160,)
plt.close()

# 11. Рисуем ETH PRICE

aligned_price = price.reindex(normalized.index)

plt.figure(figsize=(12, 5))
plt.plot(aligned_price.index, aligned_price.values)

plt.title("ETH/USD Price")
plt.xlabel("Date")
plt.ylabel("ETH price (USD)")
plt.grid(True)
plt.tight_layout()

plt.savefig(
    PLOTS_DIR / "eth_price.png",
    dpi=160,
)
plt.close()


# 12. Сохраняем конфигурации

configuration = {
    "start_time": str(normalized.index[0]),
    "end_time": str(normalized.index[-1]),
    "initial_capital": INITIAL_CAPITAL,
    "buy_hold_eth_weight": ETH_WEIGHT,
    "buy_hold_usdc_weight": USDC_WEIGHT,
    "periods_per_year": PERIODS_PER_YEAR,
    "common_observations": len(normalized),
}

with open(RESULTS_DIR / "benchmark_comparison_config.json", "w", encoding="utf-8",) as file:
    json.dump(configuration, file, ensure_ascii=False, indent=2,)

print("\nSaved files:")
print("  results/benchmark_comparison_metrics.csv")
print("  results/benchmark_comparison_equity.csv")
print("  results/benchmark_comparison_drawdowns.csv")
print("  results/benchmark_comparison_config.json")
print("  results/plots/equity_curves.png")
print("  results/plots/drawdowns.png")
print("  results/plots/eth_price.png")

print("\nComparison completed successfully.")
