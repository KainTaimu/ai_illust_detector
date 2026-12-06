from enum import Enum, auto
from collections.abc import Callable
from dataclasses import asdict
from ai_illust_detector.ai_detector import *
from ai_illust_detector.aggregation_methods import *
import json
import sys
import argparse
import numpy as np


def __ensemble(
    method: Callable[list[float], float], *args: DetectionResults
) -> list[DetectionResult]:
    ncols = len(args[0].results)
    results = args[0].results.copy()
    if not all(len(x.results) == ncols for x in args):
        raise ValueError("all args must be same len")
    probs = []
    for col in range(ncols):
        pcols = []
        for row in args:
            pcols.append(row.results[col].ai_score)
        probs.append(pcols)

    for i, x in enumerate(probs):
        ai_score = method(x)
        results[i].ai_score = ai_score
        results[i].real_score = 1 - ai_score

    return results


def __parse_mode(s: str) -> AiDetector:
    s = s.lower()
    if s not in DETECTORS:
        raise ValueError(
            f'unknown mode "{s}". must be one of [{','.join(DETECTORS.keys())}]'
        )
    return DETECTORS[s]()


def __parse_aggr_method(s: str) -> Callable[list[float], float]:
    s = s.lower()
    if s not in AGGREGATION_METHOD:
        raise ValueError(
            f'unknown aggregation method "{s}". must be one of [{','.join(AGGREGATION_METHOD.keys())}]'
        )
    return AGGREGATION_METHOD[s]


def detect_ensemble(
    files: list[str],
    aggr_method: Callable[list[float], float],
    detectors: list[AiDetector],
) -> DetectionResults:
    results = [x.detect(files) for x in detectors]
    ensemble_results = __ensemble(aggr_method, *results)
    return DetectionResults(ensemble_results)


def detect_single(files: list[str], detector: AiDetector) -> DetectionResults:
    return detector.detect(files)


def print_results(results: DetectionResults):
    for result in results.results:
        if result.ai_score < 0.4:
            print("\033[1;32m", end="")
        elif result.ai_score < 0.6:
            print("\033[1;33m", end="")
        else:
            print("\033[1;31m", end="")
        print(json.dumps(asdict(result), indent=4, ensure_ascii=False))
        print("\033[0m", end="")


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
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    mode: str = args.mode
    aggr_method: str = args.ensemble_aggregation
    files = args.files

    results: DetectionResults
    if "+" in mode:
        modes = mode.split("+")
        detectors = [__parse_mode(x) for x in modes]
        aggr = __parse_aggr_method(aggr_method)
        results = detect_ensemble(files, aggr, detectors)
    else:
        detector = __parse_mode(mode)
        results = detect_single(files, detector)

    if sys.stdout.isatty():
        print_results(results)
    else:
        print(json.dumps(asdict(results), indent=4, ensure_ascii=False))
