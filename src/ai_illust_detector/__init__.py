from dataclasses import asdict
from ai_illust_detector.ai_detector import AiDetectorBroad, AiDetectorFine
import json
import sys


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 0:
        print("USAGE: ai-illust-detector [args] [inputs]")
        sys.exit(1)

    results = AiDetectorBroad().detect(args)
    for result in results:
        if result.ai_score >= 0.5:
            print("\033[1;31m")
        else:
            print("\033[1;32m")
        print(json.dumps(asdict(result), indent=4))
        print("\033[0m")
