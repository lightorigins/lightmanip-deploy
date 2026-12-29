"""Runs LightManip-0 on a real robot."""

import argparse
import math
import os
import sys
import time
import tomllib
from http.client import HTTPException
from pathlib import Path

from .. import client
from .station import kind


def check(station):
    """Shows what the cameras see and where the hands are. The robot does not move."""
    for view, camera in station.cameras.items():
        Path(f"check-{view}.jpg").write_bytes(camera.picture(time.monotonic()))
        print(f"{view} camera: check-{view}.jpg")
    station.report()


def run(station, args):
    input("Clear the way. Press Enter to move the robot to the start pose. ")
    station.start()
    input("Place the objects. Press Enter to begin, Enter again when the task is done, and Ctrl+C to stop. ")
    client.run(station, [args.instruction], args.max_steps, time_scale=args.time_scale)


def main(argv):
    parser = argparse.ArgumentParser(prog="lightmanip real", description=__doc__)
    parser.add_argument("--config", type=Path, default="station.toml", help="your station (default: station.toml)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="save a picture from each camera and print where the hands are")
    task = commands.add_parser("run", help="run an instruction")
    task.add_argument("instruction")
    task.add_argument("--dry-run", action="store_true", help="print the model's targets without following them")
    task.add_argument("--max-steps", type=int, default=80, help="each step is one API request (default: 80)")
    task.add_argument(
        "--time-scale", type=float, default=0.5, help="1 moves as planned, 0.5 takes twice as long (default: 0.5)"
    )
    args = parser.parse_args(argv)
    if not args.config.exists():
        parser.error(f"{args.config} is missing. Copy station.toml from your robot's folder and fill it in")
    config = tomllib.loads(args.config.read_text())
    robot = kind(config)
    if args.command == "run":
        if not os.environ.get("LIGHT_API_KEY"):
            parser.error("set LIGHT_API_KEY first")
        if args.max_steps < 1 or not 0 < args.time_scale <= 1 or not math.isfinite(args.time_scale):
            parser.error("--max-steps must be at least 1, --time-scale above 0 and at most 1")
        client.Session(*robot.layout(config)).close()  # a wrong key shows before the robot is connected

    input(robot.BEFORE)
    station = robot(config, getattr(args, "dry_run", False))
    error = None
    try:
        check(station)
        if args.command == "run":
            run(station, args)
    except KeyboardInterrupt:
        print("Stopped")
    except (OSError, HTTPException, RuntimeError, ValueError) as problem:
        error = str(problem) or repr(problem)
        print(f"Stopped: {error}")
    finally:
        station.leave()
    sys.exit(1 if error else 0)
