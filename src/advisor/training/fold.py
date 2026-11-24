"""Training and validation data preparation for the current fold."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import pandas as pd

from advisor.config import ExperimentConfig
from advisor.data import load_configured_snapshot, select_dates
from advisor.features import FoldScaler, compute_features


@dataclass(frozen=True)
class TrainingData:
    """Market and feature slices for one fold's training and validation.

    The ``*_market`` frames are long OHLCV frames that start at
    ``window.data_start``, so the trailing slippage estimate is defined from
    the first feature row. The ``*_features`` frames are scaled with
    ``scaler`` and indexed by decision day (UTC); ``validation_features``
    has one row more than there are validation days (see
    ``prepare_fold_data``).
    """

    training_market: pd.DataFrame
    training_features: pd.DataFrame
    validation_market: pd.DataFrame
    validation_features: pd.DataFrame
    scaler: FoldScaler


def prepare_fold_data(
    config: ExperimentConfig, snapshot_dir: str | Path
) -> TrainingData:
    """Prepare fold-1 slices, fitting the scaler on training rows only.

    Every slice is the half-open date range ``[start, end)``. Features use
    only data up to each day's close, so computing them once on the whole
    pre-test history leaks nothing between slices; only the scaler needs to
    be restricted to the training rows.

    Raises ``ValueError`` if the snapshot fails its manifest or coverage
    checks, or the data guard rejects a date on or after ``test_start``.
    """
    market = load_configured_snapshot(config, snapshot_dir)
    features = compute_features(market)
    window = config.window

    training_features_raw = select_dates(
        features, window.train_start, window.train_end
    )
    scaler = FoldScaler().fit(training_features_raw)
    training_features = scaler.transform_frame(training_features_raw)

    # The preceding close supplies the first validation decision; its fill
    # occurs on validation_start, so no return uses data outside validation.
    validation_decision_start = window.validation_start - timedelta(days=1)
    validation_features_raw = select_dates(
        features, validation_decision_start, window.validation_end
    )
    validation_features = scaler.transform_frame(validation_features_raw)

    return TrainingData(
        training_market=select_dates(
            market, window.data_start, window.train_end
        ),
        training_features=training_features,
        validation_market=select_dates(
            market, window.data_start, window.validation_end
        ),
        validation_features=validation_features,
        scaler=scaler,
    )
