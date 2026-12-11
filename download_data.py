
import os
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

from fractal.loaders.base_loader import LoaderType
from fractal.loaders.binance import BinanceHourPriceLoader
from fractal.loaders.thegraph.uniswap_v3 import (
    UniswapV3EthereumNativePoolHourDataLoader,
)

# 1. Настройки

load_dotenv()

API_KEY = os.getenv("THE_GRAPH_API_KEY")

if not API_KEY:
    raise RuntimeError(
        "Не найден THE_GRAPH_API_KEY. "
        "Добавь ключ в файл .env"
    )

TICKER = "ETHUSDT"

POOL_ADDRESS = (
    "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8"
)

START_TIME = datetime(
    2025, 5, 1, tzinfo=timezone.utc
)

END_TIME = datetime(
    2025, 6, 1, tzinfo=timezone.utc
)

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# 2. Загрузка данных Uniswap V3 через The Graph

print("Загрузка исторических данных Uniswap V3...")

pool_loader = UniswapV3EthereumNativePoolHourDataLoader(
    API_KEY,
    POOL_ADDRESS,
    loader_type=LoaderType.CSV,
    start_time=START_TIME,
    end_time=END_TIME,
)

pool_data = pool_loader.read(with_run=True)

# Сохраняем исходные данные пула
pool_data.to_csv(
    OUTPUT_DIR / "uniswap_v3_pool_raw.csv"
)

print("Данные пула загружены:", len(pool_data))


# 3. Загрузка исторических цен ETH через Binance

print("Загрузка исторических цен Binance...")

price_loader = BinanceHourPriceLoader(
    TICKER,
    loader_type=LoaderType.CSV,
    start_time=START_TIME,
    end_time=END_TIME,
)

price_data = price_loader.read(with_run=True)

price_data.to_csv(
    OUTPUT_DIR / "binance_prices_raw.csv"
)

print("Цены загружены:", len(price_data))

# 4. Объединение данных

print("Объединение временных рядов...")

data = pool_data.join(
    price_data,
    how="inner",
    rsuffix="_binance",
)

data = data.loc[START_TIME:END_TIME]
data = data.sort_index()


# 5. Очистка данных

# Удаляем строки с пропущенными значениями
data = data.dropna()

# Удаляем некорректные наблюдения
data = data[
    (data["tvl"] > 0)
    & (data["volume"] >= 0)
    & (data["fees"] >= 0)
    & (data["liquidity"] >= 0)
    & (data["price"] > 0)
]

# Удаляем дублирующиеся временные метки
data = data[
    ~data.index.duplicated(keep="last")
]

data = data.sort_index()

if data.empty:
    raise RuntimeError(
        "После очистки не осталось данных. "
        "Проверь период и загрузчики."
    )


# 6. Сохранение итогового набора данных

output_file = OUTPUT_DIR / "eth_usdc_hourly.csv"

data.to_csv(output_file)


# 7. Отчёт о загруженных данных

print("\nЗагрузка завершена.")

print("Количество наблюдений:", len(data))
print("Начало периода:", data.index.min())
print("Конец периода:", data.index.max())

print("\nКолонки:")
print(data.columns.tolist())

print("\nПервые строки:")
print(data.head())

print("\nСтатистика:")
print(data.describe())

print("\nФайл сохранён:", output_file)