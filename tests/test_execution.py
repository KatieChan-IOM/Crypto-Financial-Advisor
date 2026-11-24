"""Overnight drift, fill costs and intraday drift of one trade step.

execute_trade_step is the close-to-next-open engine shared by the
environment and the baselines, so these tests pin its arithmetic with
hand-worked numbers. The constants below describe one small portfolio (BTC,
ETH and implicit cash) whose prices make every leg easy to compute by hand,
and _step runs the engine on it with any argument replaced.
"""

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
    """Run the engine on the module's example with arguments replaced.

    overrides swap the weights or a price array by name, so a test changes
    only the input it is about; target=None holds through the fill.
    """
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
    """Holding through the fill only drifts the portfolio and costs nothing.

    The return is the overnight and intraday price moves weighted by the
    holdings, with cash earning nothing.
    """
    result = _step(target=None)

    # 0.5 * 21% + 0.25 * -10% over the two legs, with cash earning nothing.
    assert result.portfolio_return == pytest.approx(0.08)
    assert result.weights_at_fill == pytest.approx(FILL_WEIGHTS)
    # The holdings end at 0.605 BTC, 0.225 ETH and 0.25 cash, a portfolio
    # worth 1.08, so the weights are divided by 1.08.
    assert result.weights_at_close == pytest.approx(
        np.array([0.5 * 1.21, 0.25 * 0.9]) / 1.08
    )
    assert result.costs.turnover == 0.0
    assert result.costs.total == 0.0


def test_holding_is_the_same_as_targeting_the_drifted_weights() -> None:
    """Targeting the weights already held at the fill trades nothing.

    Even with a positive spread, holding and "rebalancing" to the drifted
    weights agree, so a baseline that holds is not charged for drift.
    """
    held = _step(target=None, half_spreads=np.array([0.01, 0.01]))

    explicit = _step(
        target=held.weights_at_fill, half_spreads=np.array([0.01, 0.01])
    )

    assert explicit.portfolio_return == pytest.approx(held.portfolio_return)
    assert explicit.costs.total == 0.0


def test_trading_pays_fee_and_slippage_on_the_drifted_weights() -> None:
    """Costs are charged on the trade from the drifted weights at the fill.

    Moving to all-ETH sells the BTC that has drifted up and buys the missing
    ETH. Using the close weights instead would mis-state turnover, since the
    overnight move changes what is held when the order is filled.
    """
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
    """The caller's weight and target arrays are neither mutated nor aliased.

    Strategies keep their weights between steps, so a result that shared
    memory with them would corrupt the next step.
    """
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
    """Weights and the three price arrays must be 1-D and the same length.

    Each parameter breaks one argument: an extra price, a missing price and a
    two-dimensional price or weight array.
    """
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
    """Negative, over-budget and non-finite starting weights are refused.

    The parameters are a negative weight, a sum above 1, NaN, infinity and a
    sum just beyond the 1e-9 rounding tolerance accepted below. Long-or-
    cash holdings are never short or leveraged.
    """
    with pytest.raises(ValueError, match="finite, non-negative and sum to"):
        _step(weights_at_close=np.array(weights))


def test_starting_weights_may_exceed_one_by_rounding_error() -> None:
    """A weight sum up to 1e-9 above 1 is accepted as rounding error.

    Weights that earlier steps produced can drift by a few ulps, and a strict
    check would abort a long run. Prices are flat so that nothing but the
    weights could move the return.
    """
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
    """Zero, negative, NaN and infinite prices are refused in every array.

    The parameters are which price argument is corrupted and the bad value in
    its first slot; a zero or negative price would make a return undefined.
    """
    with pytest.raises(ValueError, match="prices must be finite and positive"):
        _step(**{argument: np.array([bad, 50.0])})


@pytest.mark.parametrize(
    "target", [np.array([0.7, 0.7]), np.array([-0.1, 0.5]), np.array([1.0])]
)
def test_invalid_targets_are_rejected_by_the_shared_cost_function(
    target: np.ndarray,
) -> None:
    """Over-budget, negative and wrong-length targets are refused.

    The check lives in the shared cost function, so the environment and the
    baselines cannot bypass the long-or-cash rule through the engine.
    """
    with pytest.raises(ValueError, match="weights must"):
        _step(target=target)


def test_costs_must_stay_below_the_portfolio_value() -> None:
    """Costs that consume the whole portfolio raise instead of going negative.

    A fee rate below 100% does not guarantee this, because a full switch has
    a turnover of 2: a fee of 0.49 leaves 2% of the portfolio, 0.5 nothing.
    """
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

    # Prices are flat, so the return is the cost alone: 2 * 0.49 = 98% lost.
    result = _step(target=switch, fee_rate=0.49, **kwargs)
    assert result.portfolio_return == pytest.approx(-0.98)
    # At 0.5 the cost is 2 * 0.5 = 100% of the portfolio, which is refused.
    with pytest.raises(ValueError, match="less than portfolio value"):
        _step(target=switch, fee_rate=0.5, **kwargs)
