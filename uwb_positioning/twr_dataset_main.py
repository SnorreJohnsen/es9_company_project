import argparse
import os
import time

from uwb_positioning.config import load_simulator_config

from uwb_positioning.providers.tu_delft_dataset_provider.twr_provider import TwrDatasetProvider

from uwb_positioning.processing.coordinate_transform import LocalFluToNedTransformer, NedToGeographicTransformer
from uwb_positioning.processing.trilateration import TrilaterationSolver
from uwb_positioning.processing.validation import MeasurementValidator

from uwb_positioning.outputs.gps_input import GpsInputOutput
from uwb_positioning.outputs.mavlink_connection import MavlinkConnection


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
PATHS = ("square", "triangle", "octagon", "hourglass", "star", "random")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="twr_dataset_main.py",
                                     description="Replay twr flight log from the TU Delft dateset",
                                     )
    parser.add_argument("dataset_dir", 
                        help="Path to twr directory within the dataset directory containing the flight path csv logs")
    parser.add_argument("flight_path", choices=PATHS,
                        help="Recorded flight trajectory")
    parser.add_argument("--run", type=int, choices=(1, 2), default=1, 
                        help="Recording number (default: 1)")
    parser.add_argument("--anchors", type=int, nargs="+", choices=tuple(ANCHORS), default=None,
                        help="anchor_ids to use. fx --anchors 0 1 2 3 4 (default: all available anchors)")
    return parser.parse_args()

def find_dataset(directory: str,
                 flight_path: str,
                 run: int,
                 ) -> str:
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"Dataset directory not found: {directory}")

    suffix = f"twr_{flight_path.lower()}.csv"

    files = sorted(os.path.join(directory, filename)
                   for filename in os.listdir(directory)
                   if filename.lower().endswith(suffix)
                   )
    return files[run - 1]

def main() -> None:
    args = parse_arguments()
    dataset = os.path.abspath(find_dataset(args.dataset_dir, args.flight_path, args.run))

    # select anchors
    anchor_ids = (tuple(args.anchors) if args.anchors is not None else None)
    selected_anchors = (ANCHORS if anchor_ids is None
                        else {anchor_id: ANCHORS[anchor_id] for anchor_id in anchor_ids}
                        )

    config = load_simulator_config()

    config.trilateration.anchors = selected_anchors.copy()
    (config.local_transformer.origin_x,
     config.local_transformer.origin_y,
     config.local_transformer.origin_z,
     ) = ANCHORS[0]

    for axis in ("x", "y", "z"):
        setattr(config.validator, f"{axis}_min", -20.0)
        setattr(config.validator, f"{axis}_max", 20.0)

    provider = TwrDatasetProvider(dataset, anchor_ids=anchor_ids)

    trilateration = TrilaterationSolver(config.trilateration)

    flu_to_ned = LocalFluToNedTransformer(config.local_transformer)
    ned_to_geographic = NedToGeographicTransformer(config.geographic_transformer)

    validator = MeasurementValidator(config.validator)

    mavlink_connection = MavlinkConnection(config.mavlink)
    gps_output = GpsInputOutput(mavlink_connection)

    send_period_s = 1.0 / config.mavlink.send_rate_hz

    try:
        provider.connect()
        mavlink_connection.connect()

        if not mavlink_connection.wait_for_heartbeat():
            print("No MAVLink connection, stopping replay.")
            return

        origin = ANCHORS[0]
        print(f"Replaying {os.path.basename(dataset)}",
              f"flight log: {args.flight_path}",
              f"origin = anchor 0 {origin}",
              )
        
        next_send_time = time.monotonic()
        
        while not provider.finished:

            raw_measurement = provider.get_measurement()

            if raw_measurement is None:
                time.sleep(0.001) # to not overload cpu
                continue

            solved_measurement = trilateration.solve(raw_measurement)

            if solved_measurement is None:
                continue

            transformed_ned_measurement = flu_to_ned.transform(solved_measurement)

            current_time = time.monotonic()

            # send one message per configured send period
            if current_time >= next_send_time:

                validated_measurement = validator.validate(transformed_ned_measurement)

                if validated_measurement.valid:
                    transformed_geographic_measurement = ned_to_geographic.transform(validated_measurement)
                    gps_output.send(transformed_geographic_measurement)

                else:
                    print("Measurement rejected: ",
                          f"{validated_measurement.rejection_reason}",
                          )
                
                next_send_time += send_period_s

                # catch up loop if send slots get missed
                while next_send_time <= current_time:
                    next_send_time += send_period_s

            time.sleep(0.001) # fast polling without overloading CPU

    except KeyboardInterrupt:
        print("\nStopping replay...")

    finally:
        provider.disconnect()
        mavlink_connection.close()

if __name__ == "__main__":
    main()
