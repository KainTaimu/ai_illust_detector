from dataclasses import asdict
from ai_illust_detector.ai_detector import *
import json
import sys
import argparse


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-m", "--mode", choices=["legekka", "saltacc", "deepfakedet"], default="legekka"
    )
    parser.add_argument("files", nargs="+")
    args = parser.parse_args()

    files = args.files

    detector: AiDetector
    match args.mode:
        case "legekka":
            detector = AiDetectorLegekka()
        case "saltacc":
            detector = AiDetectorSaltacc()
        case "deepfakedet":
            detector = AiDetectorDeepfakeDet()

    for result in detector.detect(files):
        if result.ai_score >= 0.5:
            print("\033[1;31m")
        else:
            print("\033[1;32m")
        print(json.dumps(asdict(result), indent=4, ensure_ascii=False))
        print("\033[0m")
