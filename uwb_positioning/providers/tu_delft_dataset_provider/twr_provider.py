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
                 ) -> None:
        self.dataset_path = dataset_path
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

        times = df["timetick"]
        self._times = times.to_numpy(dtype=float)

        self._ranges = {anchor_id: df[f"twr{anchor_id}"].to_numpy(dtype=float)
                        for anchor_id in range(8)
                        if f"twr{anchor_id}" in df
                        }
        if not self._ranges:
            raise ValueError("csv file has no twr0 ... twr7 columns")

        self._index = 0
        self._start = self._timestamp_us = None
        self._connected = True
        print(f"TWR replay: {self.dataset_path} ({len(self._times)} samples")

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

