from enum import Enum, auto
from collections.abc import Callable
from dataclasses import asdict
from ai_illust_detector.ai_detector import *
from ai_illust_detector.aggregation_methods import *
from ai_illust_detector.cli import run
import json
import sys
import argparse
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m",
        "--mode",
        default="legekka",
        help=f"detection modes to use. to enable ensemble mode, combine detectors with +. [{','.join(DETECTORS.keys())}]",
    )
    parser.add_argument(
        "--ensemble-aggregation",
        choices=["average", "geomean", "logodds"],
        default="average",
        help=f"how to calculate ensemble probabilities. [{','.join(AGGREGATION_METHOD.keys())}]",
    )
    parser.add_argument(
        "-s",
        "--server",
        action="store_true",
        help="run as webserver. send base64 encoded images to /detect endpoint",
    )
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    if args.server:
        return

    cli.run(
        mode=args.mode, ensemble_aggregation=args.ensemble_aggregation, files=args.files
    )
