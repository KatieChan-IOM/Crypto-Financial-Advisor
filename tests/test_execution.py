"""Overnight drift, fill costs and intraday drift of one trade step."""

from __future__ import annotations

import numpy as np
import pytest

from advisor.execution import execute_trade_step

# 50% BTC, 25% ETH, 25% cash. BTC gains 10% overnight and 10% intraday, ETH
# is flat overnight and loses 10% intraday.
WEIGHTS = np.array([0.5, 0.25])
CLOSES = np.array([100.0, 50.0])
OPENS = np.array([110.0, 50.0])
NEXT_CLOSES = np.array([121.0, 45.0])
# After the overnight move the portfolio is worth 1.05, so the weights are
# 0.55/1.05 and 0.25/1.05.
FILL_WEIGHTS = np.array([0.55, 0.25]) / 1.05


def _step(target=None, fee_rate=0.001, half_spreads=None, **overrides):
    arguments = {
        "weights_at_close": WEIGHTS,
        "close_prices": CLOSES,
        "next_open_prices": OPENS,
        "next_close_prices": NEXT_CLOSES,
        **overrides,
    }
    return execute_trade_step(
        arguments["weights_at_close"],
        target,
        arguments["close_prices"],
        arguments["next_open_prices"],
        arguments["next_close_prices"],
        fee_rate,
        half_spreads,
    )


def test_holding_equals_buy_and_hold_with_no_costs() -> None:
    result = _step(target=None)

    # 0.5 * 21% + 0.25 * -10% over the two legs, with cash earning nothing.
    assert result.portfolio_return == pytest.approx(0.08)
    assert result.weights_at_fill == pytest.approx(FILL_WEIGHTS)
    assert result.weights_at_close == pytest.approx(
        np.array([0.5 * 1.21, 0.25 * 0.9]) / 1.08
    )
    assert result.costs.turnover == 0.0
    assert result.costs.total == 0.0


def test_holding_is_the_same_as_targeting_the_drifted_weights() -> None:
    held = _step(target=None, half_spreads=np.array([0.01, 0.01]))

    explicit = _step(
        target=held.weights_at_fill, half_spreads=np.array([0.01, 0.01])
    )

    assert explicit.portfolio_return == pytest.approx(held.portfolio_return)
    assert explicit.costs.total == 0.0


def test_trading_pays_fee_and_slippage_on_the_drifted_weights() -> None:
    spreads = np.array([0.001, 0.002])
    sold_btc, bought_eth = FILL_WEIGHTS[0], 1.0 - FILL_WEIGHTS[1]

    result = _step(
        target=np.array([0.0, 1.0]), fee_rate=0.001, half_spreads=spreads
    )

    turnover = sold_btc + bought_eth
    slippage = sold_btc * 0.001 + bought_eth * 0.002
    assert result.costs.turnover == pytest.approx(turnover)
    assert result.costs.fee == pytest.approx(0.001 * turnover)
    assert result.costs.slippage == pytest.approx(slippage)
    # All-ETH: the overnight gain, a haircut at the fill, then ETH's -10%.
    expected = 1.05 * (1 - 0.001 * turnover - slippage) * 0.9 - 1
    assert result.portfolio_return == pytest.approx(expected)
    assert result.weights_at_close == pytest.approx([0.0, 1.0])


def test_the_inputs_are_not_changed() -> None:
    weights, target = np.array([0.5, 0.25]), np.array([1.0, 0.0])

    result = _step(target=target, weights_at_close=weights)
    # Writing to the results must not reach the caller's arrays either.
    result.weights_at_fill[:] = 0.0
    result.weights_at_close[:] = 0.0

    assert weights.tolist() == [0.5, 0.25]
    assert target.tolist() == [1.0, 0.0]


@pytest.mark.parametrize(
    "overrides",
    [
        {"close_prices": np.array([100.0, 50.0, 10.0])},
        {"next_open_prices": np.array([110.0])},
        {"next_close_prices": np.array([[121.0, 45.0]])},
        {"weights_at_close": np.array([[0.5, 0.25]])},
    ],
)
def test_weights_and_prices_must_have_matching_shapes(
    overrides: dict[str, np.ndarray],
) -> None:
    with pytest.raises(ValueError, match="matching shapes"):
        _step(**overrides)


@pytest.mark.parametrize(
    "weights",
    [
        [-0.1, 0.5],
        [0.6, 0.6],
        [np.nan, 0.1],
        [np.inf, 0.0],
        [0.5, 0.5 + 2e-9],
    ],
)
def test_invalid_starting_weights_are_rejected(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="finite, non-negative and sum to"):
        _step(weights_at_close=np.array(weights))


def test_starting_weights_may_exceed_one_by_rounding_error() -> None:
    result = _step(
        weights_at_close=np.array([0.5, 0.5 + 5e-10]),
        close_prices=OPENS,
        next_open_prices=OPENS,
        next_close_prices=OPENS,
    )

    assert result.portfolio_return == pytest.approx(0.0)


@pytest.mark.parametrize("bad", [0.0, -1.0, np.nan, np.inf])
@pytest.mark.parametrize(
    "argument", ["close_prices", "next_open_prices", "next_close_prices"]
)
def test_prices_must_be_finite_and_positive(argument: str, bad: float) -> None:
    with pytest.raises(ValueError, match="prices must be finite and positive"):
        _step(**{argument: np.array([bad, 50.0])})


@pytest.mark.parametrize(
    "target", [np.array([0.7, 0.7]), np.array([-0.1, 0.5]), np.array([1.0])]
)
def test_invalid_targets_are_rejected_by_the_shared_cost_function(
    target: np.ndarray,
) -> None:
    with pytest.raises(ValueError, match="weights must"):
        _step(target=target)


def test_costs_must_stay_below_the_portfolio_value() -> None:
    # A full switch from BTC to ETH trades a turnover of 2.
    all_btc = np.array([1.0, 0.0])
    switch = np.array([0.0, 1.0])
    flat = np.array([100.0, 50.0])
    kwargs = {
        "weights_at_close": all_btc,
        "close_prices": flat,
        "next_open_prices": flat,
        "next_close_prices": flat,
    }

    result = _step(target=switch, fee_rate=0.49, **kwargs)
    assert result.portfolio_return == pytest.approx(-0.98)
    with pytest.raises(ValueError, match="less than portfolio value"):
        _step(target=switch, fee_rate=0.5, **kwargs)
