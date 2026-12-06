from json import dumps
from ai_illust_detector.ai_detector import AiDetectorBroad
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
        print(result)
        print("\033[0m")
