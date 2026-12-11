
from pathlib import Path

import numpy as np
import pandas as pd


# Пути
INPUT_FILE = Path("data/eth_usdc_hourly.csv")
OUTPUT_FILE = Path("data/eth_usdc_prepared.csv")

# Параметры
VOLATILITY_WINDOW = 24


def main():
    print("Чтение исторических данных...")

    data = pd.read_csv(INPUT_FILE, index_col=0, parse_dates=True,)
    data.index = pd.to_datetime(data.index, utc=True)
    data = data.sort_index()

    if data.index.has_duplicates:
        raise ValueError("Обнаружены повторяющиеся временные отметки.")

    required = [
        "tvl",
        "volume",
        "fees",
        "liquidity",
        "price",
        "price_binance",
    ]

    missing_columns = set(required) - set(data.columns)
    if missing_columns:
        raise ValueError(f"Не хватает колонок: {missing_columns}")

    print(f"Исходных наблюдений: {len(data)}")

    # Проверка положительных цен
    if (data["price"] <= 0).any():
        raise ValueError("Обнаружены неположительные цены Uniswap.")

    if (data["price_binance"] <= 0).any():
        raise ValueError("Обнаружены неположительные цены Binance.")

    # Единая котировка ETH/USD
    data["price_eth_usd"] = 1 / data["price"]

    # Отклонение от Binance
    data["price_deviation_pct"] = (data["price_eth_usd"] / data["price_binance"] - 1) * 100

    # Логарифмические доходности
    elapsed = data.index.to_series().diff()
    valid_hour = elapsed == pd.Timedelta(hours=1)

    data["log_return"] = np.log(data["price_eth_usd"] / data["price_eth_usd"].shift(1))
    data.loc[~valid_hour, "log_return"] = np.nan

    # Реализованная волатильность за 24 последовательных часа
    data["volatility_24h"] = (data["log_return"].rolling(VOLATILITY_WINDOW, min_periods=VOLATILITY_WINDOW).std())

    # Диагностика временного ряда
    expected = pd.date_range(start=data.index.min(), end=data.index.max(), freq="h",)
    missing_hours = expected.difference(data.index)

    print("\nПроверка данных:")
    print("Период:", data.index.min(), "—", data.index.max())
    print("Наблюдений:", len(data))
    print("Пропущенных часов:", len(missing_hours))
    print("Пропуски по колонкам:")
    print(data.isna().sum())

    print("\nКорреляция ETH/USD Uniswap и Binance:", data["price_eth_usd"].corr(data["price_binance"]),)

    # Сохраняем данные, не удаляя строки с пропусками:
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_FILE, index_label="time")

    print("\nПодготовка завершена.")
    print("Файл сохранён:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
