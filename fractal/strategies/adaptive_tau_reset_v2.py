
from dataclasses import dataclass
from datetime import timedelta
from math import exp, log, sqrt
from statistics import stdev

from fractal.core.base import (
    Action,
    ActionToTake,
    BaseStrategy,
    BaseStrategyParams,
    NamedEntity,
)
from fractal.core.entities import (
    UniswapV3LPConfig,
    UniswapV3LPEntity,
)


class AdaptiveTauResetV2Exception(Exception):
    pass


def _delegate_uniswap_cash(strategy: BaseStrategy) -> float:
    return strategy.get_entity(
        "UNISWAP_V3"
    ).internal_state.cash


@dataclass
class AdaptiveTauResetV2Params(BaseStrategyParams):
    INITIAL_BALANCE: float = 1_000_000.0

    # Volatility estimation
    VOL_WINDOW: int = 24
    VOL_MULTIPLIER: float = 2.0
    WIDTH_HORIZON_HOURS: float = 48.0

    # Adaptive range width: logarithmic half-width
    MIN_HALF_WIDTH: float = 0.02
    MAX_HALF_WIDTH: float = 0.15
    INITIAL_HALF_WIDTH: float = 0.06


class AdaptiveTauResetV2(
    BaseStrategy[AdaptiveTauResetV2Params]
):
    """
    Event-driven volatility-aware Uniswap V3 LP strategy.

    Rebalances only when price exits the active range.
    There is no scheduled time-based reset and no
    center-deviation reset.
    """

    token0_decimals: int = -1
    token1_decimals: int = -1
    tick_spacing: int = -1

    def __init__(
        self,
        params: AdaptiveTauResetV2Params,
        *args,
        debug: bool = False,
        token0_decimals: int | None = None,
        token1_decimals: int | None = None,
        tick_spacing: int | None = None,
        pool_fee_rate: float = 0.003,
        slippage_pct: float = 0.001,
        protocol_fee: float = 0.0,
        fee_model: str = "auto",
        gas_cost_per_mint: float = 10.0,
        gas_cost_per_burn: float = 10.0,
        gas_cost_per_collect: float = 5.0,
        **kwargs,
    ):
        self._token0_decimals = (
            token0_decimals
            if token0_decimals is not None
            else self.__class__.token0_decimals
        )
        self._token1_decimals = (
            token1_decimals
            if token1_decimals is not None
            else self.__class__.token1_decimals
        )
        self._tick_spacing = (
            tick_spacing
            if tick_spacing is not None
            else self.__class__.tick_spacing
        )

        if (
            self._token0_decimals == -1
            or self._token1_decimals == -1
            or self._tick_spacing == -1
        ):
            raise AdaptiveTauResetV2Exception(
                "Specify token decimals and tick spacing."
            )

        self._lp_config_kwargs = {
            "pool_fee_rate": pool_fee_rate,
            "slippage_pct": slippage_pct,
            "protocol_fee": protocol_fee,
            "fee_model": fee_model,
            "gas_cost_per_mint": gas_cost_per_mint,
            "gas_cost_per_burn": gas_cost_per_burn,
            "gas_cost_per_collect": gas_cost_per_collect,
        }

        super().__init__(
            *args,
            params=params,
            debug=debug,
            **kwargs,
        )

        self.deposited_initial_funds = False

        self._current_timestamp = None
        self._last_observed_timestamp = None
        self._last_observed_price = None

        self._hourly_returns = []
        self._active_half_width = params.INITIAL_HALF_WIDTH

    def step(self, observation):
        self._current_timestamp = observation.timestamp
        return super().step(observation)

    def set_up(self):
        lp_config = UniswapV3LPConfig(
            token0_decimals=self._token0_decimals,
            token1_decimals=self._token1_decimals,
            **self._lp_config_kwargs,
        )

        self.register_entity(
            NamedEntity(
                entity_name="UNISWAP_V3",
                entity=UniswapV3LPEntity(lp_config),
            )
        )

    def _update_volatility(self, current_price: float):
        timestamp = self._current_timestamp

        if timestamp is None:
            return

        previous_timestamp = self._last_observed_timestamp
        previous_price = self._last_observed_price

        if previous_timestamp is not None:
            elapsed = timestamp - previous_timestamp

            # Only accept genuine one-hour returns.
            # A data gap does not erase valid older returns.
            if (
                elapsed == timedelta(hours=1)
                and previous_price is not None
                and previous_price > 0
                and current_price > 0
            ):
                self._hourly_returns.append(
                    log(current_price / previous_price)
                )

                self._hourly_returns = (
                    self._hourly_returns[
                        -self._params.VOL_WINDOW:
                    ]
                )

        self._last_observed_timestamp = timestamp
        self._last_observed_price = current_price

    def _calculate_half_width(self) -> float:
        returns = self._hourly_returns
        window = self._params.VOL_WINDOW

        if len(returns) < window:
            return self._params.INITIAL_HALF_WIDTH

        sigma = stdev(returns)

        raw_width = (
            self._params.VOL_MULTIPLIER
            * sigma
            * sqrt(self._params.WIDTH_HORIZON_HOURS)
        )

        return max(
            self._params.MIN_HALF_WIDTH,
            min(
                raw_width,
                self._params.MAX_HALF_WIDTH,
            ),
        )

    def predict(self) -> list[ActionToTake]:
        entity: UniswapV3LPEntity = self.get_entity(
            "UNISWAP_V3"
        )

        current_price = entity.global_state.price

        if current_price <= 0:
            raise AdaptiveTauResetV2Exception(
                "Current pool price must be positive."
            )

        self._update_volatility(current_price)

        # First step: deposit capital.
        if (
            not entity.is_position
            and not self.deposited_initial_funds
        ):
            self.deposited_initial_funds = True
            self._debug("Depositing initial capital.")
            return self._deposit_to_lp()

        # Open initial position after deposit.
        if not entity.is_position:
            self._debug("Opening initial LP position.")
            return self._rebalance()

        lower = entity.internal_state.price_lower
        upper = entity.internal_state.price_upper

        # Only reset when price exits the active range.
        outside_range = (
            current_price < lower
            or current_price > upper
        )

        if outside_range:
            self._debug(
                "Range exit detected: "
                f"price={current_price:.4f}, "
                f"range=[{lower:.4f}, {upper:.4f}]"
            )
            return self._rebalance()

        return []

    def _deposit_to_lp(self) -> list[ActionToTake]:
        return [
            ActionToTake(
                entity_name="UNISWAP_V3",
                action=Action(
                    action="deposit",
                    args={
                        "amount_in_notional":
                            self._params.INITIAL_BALANCE
                    },
                ),
            )
        ]

    def _rebalance(self) -> list[ActionToTake]:
        entity: UniswapV3LPEntity = self.get_entity(
            "UNISWAP_V3"
        )

        reference_price = entity.global_state.price
        half_width = self._calculate_half_width()

        price_lower = reference_price * exp(-half_width)
        price_upper = reference_price * exp(half_width)

        actions = []

        if entity.internal_state.liquidity > 0:
            actions.append(
                ActionToTake(
                    entity_name="UNISWAP_V3",
                    action=Action(
                        action="close_position",
                        args={},
                    ),
                )
            )

        actions.append(
            ActionToTake(
                entity_name="UNISWAP_V3",
                action=Action(
                    action="open_position",
                    args={
                        "amount_in_notional":
                            _delegate_uniswap_cash,
                        "price_lower": price_lower,
                        "price_upper": price_upper,
                    },
                ),
            )
        )

        self._active_half_width = half_width

        self._debug(
            "V2 position opened: "
            f"price={reference_price:.4f}, "
            f"half_width={half_width:.5f}, "
            f"range=[{price_lower:.4f}, {price_upper:.4f}]"
        )

        return actions
