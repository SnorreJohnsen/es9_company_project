import math
import random
import time

from uwb_positioning.config import CircleConfig, LineConfig, SimulatorConfig, TrilaterationConfig
from uwb_positioning.models import RangeMeasurement, RangeSetMeasurement
from uwb_positioning.providers.base import PositionProvider
from uwb_positioning.providers.simulator.trajectories import calculate_circle_position, calculate_line_position


class SimulatedRangeProvider(PositionProvider):
    def __init__(self,
                 config: SimulatorConfig,
                 trilateration_config: TrilaterationConfig,
                 ) -> None:
        self.config = config
        self.trilateration_config = trilateration_config

        self.start_time: float | None = None
        self.random_generator = random.Random(self.config.random_seed)

        self.last_true_position: tuple[float, float, float] | None = None

    def connect(self) -> None:
        self.start_time = time.monotonic()

        trajectory_name = type(self.config.trajectory).__name__.removesuffix("Config")

        print("Simulated range provider connected",
              f"Trajectory: {trajectory_name}",
              f"Speed: {self.config.speed_mps}",
              )

    def get_measurement(self) -> RangeSetMeasurement:

        if self.start_time is None:
            raise RuntimeError("Provider not connected")

        elapsed_time = time.monotonic() - self.start_time

        true_position = self._calculate_position(elapsed_time)
        self.last_true_position = true_position

        timestamp_us = time.monotonic_ns() // 1000
        ranges = {}

        for anchor_id, anchor_position in self.trilateration_config.anchors.items():
            distance = math.dist(true_position, anchor_position)
            noisy_distance = self._add_noise(distance)

            ranges[anchor_id] = RangeMeasurement(timestamp_us=timestamp_us,
                                                 anchor_id=anchor_id,
                                                 distance_m=noisy_distance,
                                                 std_m=self.config.noise_std,
                                                 )
        return RangeSetMeasurement(timestamp_us=timestamp_us,
                                       ranges=ranges,
                                       )


    def _calculate_position(self,
                            elapsed_time: float,
                            ) -> tuple[float, float, float]:

        trajectory = self.config.trajectory

        if isinstance(trajectory, CircleConfig):
            return calculate_circle_position(elapsed_time=elapsed_time,
                                             speed=self.config.speed_mps,
                                             config=trajectory,
                                             )

        if isinstance(trajectory, LineConfig):
            return calculate_line_position(elapsed_time=elapsed_time,
                                           speed=self.config.speed_mps,
                                           config=trajectory,
                                           )

        raise TypeError("Unsupported trajectory configuration:",
                        f"{type(trajectory).__name__}",
                        )

    def _add_noise(self,
                   distance: float,
                   ) -> float:
        noise_std = self.config.noise_std
        return max(0.0,
                   distance + self.random_generator.gauss(0.0, noise_std),
                   )

    def disconnect(self) -> None:
        self.start_time = None
        print("Simulated position provider disconnected")
