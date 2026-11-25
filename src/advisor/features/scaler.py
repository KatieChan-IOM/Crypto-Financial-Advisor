"""Z-score scaling fitted on one fold's training window only.

Fitting on the training rows alone keeps validation statistics out of the
inputs (no look-ahead); the fitted scaler is then applied unchanged to
validation rows.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


class FoldScaler:
    """Z-score scaler (population std) fitted on training rows only.

    Fit it on the training slice, then apply it unchanged to validation
    rows. Constant columns get a std of 1 so they scale to zero. Scaled
    values are not clipped in the prototype (only two training observations
    exceed 5 sigma).

    Attributes:
        columns_: Fitted column labels, which transform requires in the
            same order; None until fitted.
        mean_: Per-column training mean; None until fitted.
        std_: Per-column training population standard deviation (1.0 for
            constant columns); None until fitted.
    """

    def __init__(self) -> None:
        """Create an unfitted scaler; call fit or load before use."""
        self.columns_: list[str] | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, features: pd.DataFrame) -> FoldScaler:
        """Fit the column means and standard deviations on features.

        Pass the training window only. Returns self so calls can chain.

        Raises:
            TypeError: If features is not a DataFrame.
            ValueError: If it has no rows or contains non-finite values.
        """
        values = self._values(features)
        if len(values) == 0:
            raise ValueError("features must have at least one row")
        self.columns_ = [str(column) for column in features.columns]
        self.mean_ = values.mean(axis=0)
        std = values.std(axis=0)
        # A column that is constant up to float noise (e.g. 0.1 + 0.1 + 0.1
        # averaging to 0.1 + 1 ulp) has a tiny non-zero std; dividing by it
        # would blow the noise up to order one. Treat it as constant instead.
        scale = np.maximum(1.0, np.max(np.abs(values), axis=0))
        tolerance = np.finfo(float).eps * scale * 8
        self.std_ = np.where(std <= tolerance, 1.0, std)
        return self

    def transform(self, features: pd.DataFrame) -> np.ndarray:
        """Return the scaled values as a float array of the same shape.

        Raises:
            ValueError: If the scaler is not fitted, the columns differ
                from the fitted ones, or a value is not finite.
        """
        if self.mean_ is None or self.std_ is None or self.columns_ is None:
            raise ValueError("scaler has not been fitted")
        if [str(column) for column in features.columns] != self.columns_:
            raise ValueError("feature columns do not match the fitted scaler")
        return (self._values(features) - self.mean_) / self.std_

    def transform_frame(self, features: pd.DataFrame) -> pd.DataFrame:
        """Transform features and retain their index and column labels."""
        return pd.DataFrame(
            self.transform(features),
            index=features.index,
            columns=features.columns,
        )

    def save(self, path: str | Path) -> None:
        """Write the fitted state to path as JSON (UTF-8).

        Raises:
            ValueError: If the scaler is not fitted.
        """
        if self.mean_ is None or self.std_ is None or self.columns_ is None:
            raise ValueError("scaler has not been fitted")
        payload = {
            "columns": self.columns_,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> FoldScaler:
        """Rebuild a fitted scaler from a file written by :meth:`save`.

        The payload is trusted: its keys are required but its lengths and
        values are not validated.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        scaler = cls()
        scaler.columns_ = list(payload["columns"])
        scaler.mean_ = np.array(payload["mean"], dtype=float)
        scaler.std_ = np.array(payload["std"], dtype=float)
        return scaler

    @staticmethod
    def _values(features: pd.DataFrame) -> np.ndarray:
        """Return features as a finite float array."""
        if not isinstance(features, pd.DataFrame):
            raise TypeError("features must be a DataFrame")
        values = features.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("features must be finite")
        return values
