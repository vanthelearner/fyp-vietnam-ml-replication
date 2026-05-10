from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import SplitConfig


@dataclass(slots=True)
class TimeSplit:
    split_id: int
    train_months: list[pd.Timestamp]
    val_months: list[pd.Timestamp]
    test_months: list[pd.Timestamp]
    train_index: np.ndarray
    val_index: np.ndarray
    test_index: np.ndarray

    @property
    def summary(self) -> dict[str, object]:
        return {
            "split_id": self.split_id,
            "train_start": self.train_months[0],
            "train_end": self.train_months[-1],
            "val_start": self.val_months[0],
            "val_end": self.val_months[-1],
            "test_start": self.test_months[0],
            "test_end": self.test_months[-1],
            "train_months": len(self.train_months),
            "val_months": len(self.val_months),
            "test_months": len(self.test_months),
        }


def build_time_splits(panel: pd.DataFrame, config: SplitConfig | None = None) -> list[TimeSplit]:
    cfg = config or SplitConfig()
    months = sorted(pd.Series(panel["eom"].dropna().unique()).tolist())
    total_needed = cfg.train_months + cfg.val_months + cfg.test_months
    if len(months) < total_needed:
        raise ValueError(
            f"Need at least {total_needed} unique months for a {cfg.train_months}/{cfg.val_months}/{cfg.test_months} split."
        )

    splits: list[TimeSplit] = []
    split_id = 1
    for start in range(0, len(months) - total_needed + 1, cfg.step_months):
        train_months = months[start : start + cfg.train_months]
        val_months = months[start + cfg.train_months : start + cfg.train_months + cfg.val_months]
        test_months = months[
            start + cfg.train_months + cfg.val_months : start + cfg.train_months + cfg.val_months + cfg.test_months
        ]

        train_index = np.flatnonzero(panel["eom"].isin(train_months).to_numpy())
        val_index = np.flatnonzero(panel["eom"].isin(val_months).to_numpy())
        test_index = np.flatnonzero(panel["eom"].isin(test_months).to_numpy())

        if len(train_index) == 0 or len(val_index) == 0 or len(test_index) == 0:
            continue

        splits.append(
            TimeSplit(
                split_id=split_id,
                train_months=train_months,
                val_months=val_months,
                test_months=test_months,
                train_index=train_index,
                val_index=val_index,
                test_index=test_index,
            )
        )
        split_id += 1
    if not splits:
        raise ValueError("No valid rolling windows could be built from the prepared panel.")
    return splits
