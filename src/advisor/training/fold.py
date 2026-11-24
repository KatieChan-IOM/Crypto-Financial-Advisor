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
    training_market: pd.DataFrame
    training_features: pd.DataFrame
    validation_market: pd.DataFrame
    validation_features: pd.DataFrame
    scaler: FoldScaler


def prepare_fold_data(
    config: ExperimentConfig, snapshot_dir: str | Path
) -> TrainingData:
    """Prepare fold-1 slices, fitting the scaler on training rows only."""
    market = load_configured_snapshot(config, snapshot_dir)
    features = compute_features(market)
    window = config.window

    training_features_raw = select_dates(
        features, window.train_start, window.train_end
    )
    scaler = FoldScaler().fit(training_features_raw)
    training_features = scaler.transform_frame(training_features_raw)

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
