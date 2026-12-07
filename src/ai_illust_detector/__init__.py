import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from enum import Enum, auto

import numpy as np
from transformers.utils.logging import disable_progress_bar

from ai_illust_detector.aggregation_methods import *
from ai_illust_detector.ai_detector import *
from ai_illust_detector.cli import run
from ai_illust_detector.server import run_server


def main() -> None:
    disable_progress_bar()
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
    files_action = parser.add_argument("files", nargs="*")
    args = parser.parse_args()

    if args.server:
        run_server(mode=args.mode)
        return

    if len(args.files) == 0:
        formatter = parser._get_formatter()
        formatter.add_argument(files_action)
        print(formatter.format_help().strip())
        exit(2)

    cli.run(
        mode=args.mode, ensemble_aggregation=args.ensemble_aggregation, files=args.files
    )
