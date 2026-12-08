import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import asdict
from enum import Enum, auto

import numpy as np

from ai_illust_detector.aggregation_methods import *
from ai_illust_detector.ai_detector import *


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


def print_results(
    results: DetectionResults, filenames: list[str], low: float, med: float
):
    with_filename = {
        "results": [
            {
                "filename": filename,
                "real_score": x.real_score,
                "ai_score": x.ai_score,
            }
            for x, filename in zip(results.results, filenames, strict=True)
        ]
    }

    for result in with_filename["results"]:
        ai_score = float(result["ai_score"])
        if ai_score < low:
            print("\033[1;32m", end="")
        elif ai_score < med:
            print("\033[1;33m", end="")
        else:
            print("\033[1;31m", end="")
        print(json.dumps(result, indent=4, ensure_ascii=False))
        print("\033[0m", end="")


def run(**kwargs) -> None:
    mode: str = kwargs["mode"]
    aggr_method: str = kwargs["ensemble_aggregation"]
    files = kwargs["files"]
    likely_threshold = kwargs["likely_threshold"]
    certainly_threshold = kwargs["certainly_threshold"]

    results: DetectionResults
    if "+" in mode:
        modes = mode.split("+")
        detectors = [parse_mode(x) for x in modes]
        aggr = parse_aggr_method(aggr_method)
        results = detect_ensemble(files, aggr, detectors)
    else:
        detector = parse_mode(mode)
        results = detect_single(files, detector)

    if sys.stdout.isatty():
        print_results(results, files, likely_threshold, certainly_threshold)
    else:
        print(json.dumps(asdict(results), indent=4, ensure_ascii=False))
