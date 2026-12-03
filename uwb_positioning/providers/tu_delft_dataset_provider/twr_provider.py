'''
Based on data set from 

publication:
A Computationally Efficient Moving Horizon Estimator for Ultra-Wideband Localization on Small Quadrotors

dataset can be found at the following URL:
https://data.4tu.nl/articles/dataset/Data_underlying_the_publication_A_Computationally_Efficient_Moving_Horizon_Estimator_for_UWB_Localization_on_Small_Quadrotors_/14827680/1
'''
import math
import time

import pandas as pd

from uwb_positioning.models import RangeMeasurement, RangeSetMeasurement
from uwb_positioning.providers.base import PositionProvider


class TwrDatasetProvider(PositionProvider):
    def __init__(self, 
                 dataset_path: str,
                 anchor_ids: tuple[int, ...] | None = None,
                 ) -> None:
        self.dataset_path = dataset_path

        self.anchor_ids = anchor_ids

        if anchor_ids is not None:
            if not self.anchor_ids:
                raise ValueError("No anchor_ids specified")

            if len(set(self.anchor_ids)) != len(self.anchor_ids):
                raise ValueError("Duplicate anchor_ids specified")

            if any(anchor_id not in range(8) for anchor_id in anchor_ids):
                raise ValueError("anchor_ids must be between 0 and 7")

        self._times = []
        self._ranges = {}
        self._index = 0
        self._start = None
        self._timestamp_us = None
        self._connected = False

    @property
    def finished(self) -> bool:
        return self._connected and self._index >= len(self._times)

    def connect(self) -> None:
        if self._connected:
            return

        df = pd.read_csv(self.dataset_path)
        df.columns = [str(column).strip().lower() for column in df.columns]

        if "timetick" not in df:
            raise ValueError("csv file is missing timeTick column")

        self._times = df["timetick"].to_numpy(dtype=float)

        available_anchor_ids = [anchor_id for anchor_id in range(8) if f"twr{anchor_id}" in df.columns]
        if not available_anchor_ids:
            raise ValueError("csv file has no twr0 ... twr7 columns")

        if self.anchor_ids is None:
            selected_anchor_ids = available_anchor_ids
        else:
            missing = set(self.anchor_ids) - set(available_anchor_ids)

            if missing:
                raise ValueError(f"Requested anchors are missing from dataset: {sorted(missing)}")

            selected_anchor_ids = self.anchor_ids

        # load measurements 
        self._ranges = {anchor_id: df[f"twr{anchor_id}"].to_numpy(dtype=float) for anchor_id in selected_anchor_ids}

        self._index = 0
        self._start = self._timestamp_us = None
        self._connected = True
        print(f"TWR replay: {self.dataset_path}",
              f"({len(self._times)}) samples",
              f"anchors={list(selected_anchor_ids)})"
              )

    def get_measurement(self) -> RangeSetMeasurement | None:
        if not self._connected:
            raise RuntimeError("Provider is not connected")

        if self.finished:
            return None

        if self._start is None:
            self._start = time.monotonic()
            self._timestamp_us = time.monotonic_ns() // 1000

        index = self._index

        elapsed_ms = self._times[index] - self._times[0]
        delay = self._start + elapsed_ms / 1000 - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        timestamp_us = self._timestamp_us + round(elapsed_ms * 1000)

        ranges = {}

        for anchor_id, values in self._ranges.items():
            distance = values[index]

            if math.isfinite(distance) and distance > 0:
                ranges[anchor_id] = RangeMeasurement(timestamp_us=timestamp_us,
                                                     anchor_id=anchor_id,
                                                     distance_m=distance,
                                                     )
        self._index += 1
        return RangeSetMeasurement(timestamp_us=timestamp_us, ranges=ranges) if ranges else None

    def disconnect(self) -> None:
        self._times = []
        self._ranges = {}
        self._index = 0
        self._start = self._timestamp_us = None
        self._connected = False

