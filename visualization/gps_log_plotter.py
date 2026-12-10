import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from uwb_positioning.config import GeographicTransformConfig, LocalTransformConfig
from uwb_positioning.models import GeographicMeasurement, PositionMeasurement
from uwb_positioning.processing.coordinate_transform import GeographicToNedTransformer, LocalFluToNedTransformer


# anchor placement from the TU Delft setup
ANCHORS = {0: (-4.48, -4.87, 1.16),
           1: (-4.78, 4.52, 0.67),
           2: (4.81, 4.57, 0.81),
           3: (4.91, -4.77, 0.96),
           4: (-4.34, -5.05, 2.6),
           5: (-4.91, 4.41, 2.65),
           6: (4.56, 4.77, 2.59),
           7: (4.91, -4.77, 2.53),
           }
dataset_local_transform_config = LocalTransformConfig(origin_x=ANCHORS[0][0],
                                                      origin_y=ANCHORS[0][1],
                                                      origin_z=ANCHORS[0][2],
                                                      local_x_heading_deg=0.0,
                                                      )
def parse_arduments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="GPS log plotter",
                                     description="Plots GPS CSV data from cubepilot log file",
                                     )
    parser.add_argument("filename", nargs="?",
                        help="Path to GPS CSV log file",
                        )
    parser.add_argument("-b", "--boxplot",
                        help="Path to directory containing multiple csv files from flight runs"
                        )
    parser.add_argument("-g", "--dataset-groundtruth",
                        help="Path to dataset groundtruth csv file",
                        )
    parser.add_argument("--geo",
                        action="store_true",
                        help="Plot in geographical coordinates",
                        )
    parser.add_argument("-n", "--num-measurements", type=int,
                        help="Choose the number of measurements to be plotted",
                        )
    args = parser.parse_args()

    if args.filename is None and args.boxplot is None:
        parser.error("Provider filename or --boxplot")

    if args.boxplot is not None and args.dataset_groundtruth is None:
        parser.error("--boxplot requires --dataset-groundtruth")

    return args

def extract_geographic_measurements(df: pd.DataFrame) -> list[GeographicMeasurement]:

    geo_measurements = []

    for _, row in df.iterrows():
        measurement = GeographicMeasurement(
            timestamp_us=int(row["TimeUS"]),
            latitude_deg=float(row["Lat"]),
            longitude_deg=float(row["Lng"]),
            altitude_m=float(row["Alt"]),
        )

        geo_measurements.append(measurement)

    return geo_measurements

def convert_geo_measurements_to_ned(geo_measurements: list[GeographicMeasurement]) -> list[PositionMeasurement]:

    geographic_to_ned = GeographicToNedTransformer(GeographicTransformConfig())

    ned_measurements = []

    for measurement in geo_measurements:
        ned_measurement = geographic_to_ned.transform(measurement)
        ned_measurements.append(ned_measurement)
    
    return ned_measurements

def extract_dataset_groundtruth(filename: str) -> list[PositionMeasurement]:
    df = pd.read_csv(filename)

    df.columns = df.columns.str.strip().str.lower()

    groundtruth_measurements = []

    flu_to_ned = LocalFluToNedTransformer(dataset_local_transform_config)

    for _, row in df.iterrows():
        measurement = PositionMeasurement(timestamp_us=int(row["timetick"] * 1000),
                                          frame="FLU",
                                          x=float(row["otx"]),
                                          y=float(row["oty"]),
                                          z=float(row["otz"]),
                                          )
        transformed_measurement = flu_to_ned.transform(measurement)
        groundtruth_measurements.append(transformed_measurement)
    
    return groundtruth_measurements

def translate_to_origin(measurements: list[PositionMeasurement],
                        ) -> tuple[list[float], list[float], list[float]]:
    if not measurements:
        return [], [], []

    origin = measurements[0]

    north = [measurement.x - origin.x for measurement in measurements]
    east = [measurement.y - origin.y for measurement in measurements]
    down = [measurement.z - origin.z for measurement in measurements]

    return north, east, down

def read_gps_log(filename: str) -> pd.DataFrame:
    df = pd.read_csv(filename)

    # remove invalid gps measurements
    df = pd.DataFrame(df[
        (df["NSats"] > 0) &
        df["Lat"].between(-90, 90) &
        df["Lng"].between(-180, 180)
        ].copy())

    return df

def calculate_position_errors(measurements: list[PositionMeasurement],
                              groundtruth_measurements: list[PositionMeasurement],
                              ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    if not measurements or not groundtruth_measurements:
        return None

    north, east, down = translate_to_origin(measurements)
    gt_north, gt_east, gt_down = translate_to_origin(groundtruth_measurements)

    timestamps = np.array([measurement.timestamp_us for measurement in measurements], dtype=float)
    gt_timestamps = np.array([measurement.timestamp_us for measurement in groundtruth_measurements], dtype=float)

    # compare elapsed time for start of each measurements
    timestamps -= timestamps[0]
    gt_timestamps -= gt_timestamps[0]

    # sort groundtruth by timestamp for interpolation
    order = np.argsort(gt_timestamps)
    gt_timestamps = gt_timestamps[order]
    gt_north = np.array(gt_north)[order]
    gt_east = np.array(gt_east)[order]
    gt_down = np.array(gt_down)[order]

    valid = (timestamps >= gt_timestamps[0]) & (timestamps <= gt_timestamps[-1]) # compare only measurements within groundtruth time interval

    if not np.any(valid):
        return None

    interpolated_north = np.interp(timestamps[valid], gt_timestamps, gt_north)
    interpolated_east = np.interp(timestamps[valid], gt_timestamps, gt_east)
    interpolated_down = np.interp(timestamps[valid], gt_timestamps, gt_down)

    north_error = np.array(north)[valid] - interpolated_north
    east_error = np.array(east)[valid] - interpolated_east
    down_error = np.array(down)[valid] - interpolated_down

    horizontal_error = np.sqrt(north_error**2 + east_error**2)
    vertical_error = np.abs(down_error)
    total_error = np.sqrt(horizontal_error**2 + vertical_error**2)

    return total_error, horizontal_error, vertical_error

def plot_error_boxplots(directory: str, groundtruth_filename: str) -> None:
    groundtruth_measurements = extract_dataset_groundtruth(groundtruth_filename)

    labels: list[str] = []
    total_errors: list[np.ndarray] = []
    horizontal_errors: list[np.ndarray] = []
    vertical_errors: list[np.ndarray] = []

    for filename in sorted(Path(directory).glob("*.csv")):
        df = read_gps_log(str(filename))

        geo_measurements = extract_geographic_measurements(df)
        ned_measurements = convert_geo_measurements_to_ned(geo_measurements)

        errors = calculate_position_errors(ned_measurements, groundtruth_measurements)

        if errors is None:
            continue

        total_error, horizontal_error, vertical_error = errors

        total_error = total_error[np.isfinite(total_error)]
        horizontal_error = horizontal_error[np.isfinite(horizontal_error)]
        vertical_error = vertical_error[np.isfinite(vertical_error)]

        labels.append(filename.stem)
        total_errors.append(total_error)
        horizontal_errors.append(horizontal_error)
        vertical_errors.append(vertical_error)

    if not total_errors:
        return

    fig_height = max(13.0, 0.65 * len(labels) + 9.0)
    figure, axes = plt.subplots(3, 1, figsize=(max(12.0, 1.1 * len(labels)), fig_height), sharex=True)

    boxplot_data = [total_errors, horizontal_errors, vertical_errors]
    titles = ["Total 3D position error", "Horizontal position error", "Vertical position error"]
    y_labels = ["3D error [m]", "Horizontal error [m]", "Vertical error [m]"]

    for axis, arrays, title, y_label in zip(axes, boxplot_data, titles, y_labels):
        axis.boxplot(arrays, tick_labels=labels, showfliers=True)

        axis.set_ylabel(y_label, fontsize=20)
        axis.set_title(title, fontsize=28)
        axis.tick_params(axis="both", labelsize=16)
        axis.grid(True, axis="y", alpha=0.3)

    axes[-1].tick_params(axis="x", labelrotation=35, labelsize=16)
    axes[-1].set_xlabel("Anchors used in simulation run", fontsize=20)

    figure.tight_layout()
    plt.show()

def plot_ned(df: pd.DataFrame, 
             groundtruth_filename: str | None = None, 
             num_measurements: int | None = None
             ) -> None:

    geo_measurements = extract_geographic_measurements(df)
    ned_measurements = convert_geo_measurements_to_ned(geo_measurements)

    north, east, down = translate_to_origin(ned_measurements)

    figure_2d, axes_2d = plt.subplots(figsize=(16, 7))
    figure_3d = plt.figure(figsize=(16, 7))
    axes_3d = figure_3d.add_subplot(1, 1, 1, projection="3d")

    axes_2d.plot(east[:num_measurements], north[:num_measurements], marker=".", markersize=3, label="GPS/UWB")
    axes_3d.plot(east[:num_measurements], north[:num_measurements], down[:num_measurements], marker=".", markersize=3, label="GPS/UWB")

    if groundtruth_filename is not None:

        groundtruth_measurements = extract_dataset_groundtruth(groundtruth_filename)

        gt_north, gt_east, gt_down = translate_to_origin(groundtruth_measurements)

        axes_2d.plot(gt_east[:num_measurements], gt_north[:num_measurements], marker=".", markersize=3, label="Ground truth")
        axes_3d.plot(gt_east[:num_measurements], gt_north[:num_measurements], gt_down[:num_measurements], marker=".", markersize=3, label="Ground truth")

    axes_2d.set_xlabel("East [m]", fontsize=30, labelpad=20)
    axes_2d.set_ylabel("North [m]", fontsize=30, labelpad=20)
    axes_2d.set_title("CubePilot 2D trajectory", fontsize=40)
    axes_2d.tick_params(axis="both", labelsize=24, pad=8)
    axes_2d.axis("equal")
    axes_2d.grid()
    axes_2d.legend(fontsize=26)

    axes_3d.set_xlabel("East [m]", fontsize=30, labelpad=25)
    axes_3d.set_ylabel("North [m]", fontsize=30, labelpad=25)
    axes_3d.set_zlabel("Down [m]", fontsize=30, labelpad=25)
    axes_3d.set_title("CubePilot 3D trajectory", fontsize=40)
    axes_3d.tick_params(axis="both", labelsize=24, pad=8)
    axes_3d.grid()
    axes_3d.legend(fontsize=26)

    figure_2d.tight_layout()
    figure_3d.tight_layout()

    plt.show()

def plot_geo(df: pd.DataFrame) -> None:

    plt.figure(figsize=(12, 7))

    plt.plot(df["Lng"], df["Lat"], marker=".", markersize=3)

    plt.xlabel("Longitude [degrees]")
    plt.ylabel("Latitude [degrees]")
    plt.title("CubePilot GPS trajectory (GEO)")
    plt.axis("equal")
    plt.grid()
    plt.show()

def main() -> None:
    args = parse_arduments()

    if args.boxplot is not None:
        plot_error_boxplots(args.boxplot, args.dataset_groundtruth)
        return

    df = read_gps_log(args.filename)


    if args.geo:
        plot_geo(df)
    else:
        plot_ned(df, args.dataset_groundtruth, args.num_measurements)


if __name__ == "__main__":
    main()
