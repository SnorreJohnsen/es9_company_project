import argparse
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
    parser.add_argument("filename",
                        help="Path to GPS CSV log file",
                        )
    parser.add_argument("-g", "--dataset-groundtruth",
                        help="Path to dataset groundtruth csv file",
                        )
    parser.add_argument("--geo",
                        action="store_true",
                        help="Plot in geographical coordinates",
                        )
    return parser.parse_args()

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

def plot_ned(df: pd.DataFrame, groundtruth_filename: str | None = None) -> None:

    geo_measurements = extract_geographic_measurements(df)
    ned_measurements = convert_geo_measurements_to_ned(geo_measurements)

    plt.figure(figsize=(12, 7))

    north = [measurement.x for measurement in ned_measurements]
    east = [measurement.y for measurement in ned_measurements]

    plt.plot(east, north, marker=".", markersize=3, label="GPS")

    if groundtruth_filename is not None:
        groundtruth_measurements = extract_dataset_groundtruth(groundtruth_filename)

        gt_north = [measurement.x for measurement in groundtruth_measurements]
        gt_east = [measurement.y for measurement in groundtruth_measurements]

        plt.plot(gt_east, gt_north, marker=".", markersize=3, label="Ground truth")

    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title("CubePilot GPS trajectory (NED)")
    plt.axis("equal")
    plt.grid()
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

    df = pd.read_csv(args.filename)

    # remove invalid gps measurements
    df = pd.DataFrame(df[
        (df["NSats"] > 0) &
        df["Lat"].between(-90, 90) &
        df["Lng"].between(-180, 180)
        ].copy())

    if args.geo:
        plot_geo(df)
    else:
        plot_ned(df, args.dataset_groundtruth)


if __name__ == "__main__":
    main()
