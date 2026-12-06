from ai_illust_detector.ai_detector import AiDetector
import sys


def main() -> None:
    args = sys.argv[1:]
    if len(args) == 0:
        print("USAGE: ai-illust-detector [args] [inputs]")
        sys.exit(1)

    result = AiDetector().detect(args)
    print(result)
