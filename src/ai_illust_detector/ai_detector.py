import json
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any, TypeIs

import torch
from PIL import Image
from sympy.polys.subresultants_qq_zz import res
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    pipeline,
)


@dataclass
class DetectionResults:
    results: list[DetectionResult]


@dataclass
class DetectionResult:
    real_score: float
    ai_score: float
    file: str | None = None


class AiDetector:
    @abstractmethod
    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> DetectionResults:
        pass


class AiDetectorLegekka(AiDetector):
    def __init__(self):
        self.__detector = pipeline(
            task="image-classification",
            model="legekka/AI-Anime-Image-Detector-ViT",
            device=0 if torch.cuda.is_available() else -1,
        )

    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> DetectionResults:
        try:
            if isinstance(file, str | Image.Image):
                results = self.__detector(file)
                if self.__verify(results):
                    return DetectionResults([self.__parse(file, results)])
            elif isinstance(file, list):
                results = self.__detector(file)
                if not self.__verify(results):
                    return DetectionResults(
                        [self.__parse(file[i], x) for i, x in enumerate(results)]
                    )
            raise ValueError("file not supported")
        except Exception as ex:
            raise ex

    @staticmethod
    def __verify(
        val: list[dict[str, Any]] | list[list[dict[str, Any]]],
    ) -> TypeIs[list[dict]]:
        return len(val) == 0 or isinstance(val[0], dict)

    @staticmethod
    def __parse(
        file: str | Image.Image | None,
        result: list[dict[str, Any]],
    ) -> DetectionResult:
        if len(result) == 0:
            raise ValueError()
        try:
            real = next((x for x in result if x.get("label") == "real"))
            if isinstance(real, dict):
                real_score = real.get("score")
            ai = next((x for x in result if x.get("label") == "ai"))
            if isinstance(ai, dict):
                ai_score = ai.get("score")

            if not isinstance(real_score, float):
                raise ValueError(f"expected float. got {type(real_score)}")
            if not isinstance(ai_score, float):
                raise ValueError(f"expected float. got {type(ai_score)}")

            if isinstance(file, Image.Image | None):
                return DetectionResult(real_score, ai_score)
            return DetectionResult(real_score, ai_score, file)

        except Exception as ex:
            raise ex


class AiDetectorSaltacc(AiDetector):
    def __init__(self):
        self.__detector = pipeline(
            task="image-classification",
            model="saltacc/anime-ai-detect",
            device=0 if torch.cuda.is_available() else -1,
        )

    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> DetectionResults:
        try:
            if isinstance(file, str | Image.Image):
                results = self.__detector(file)
                if self.__verify(results):
                    return DetectionResults([self.__parse(file, results)])
            elif isinstance(file, list):
                results = self.__detector(file)
                if not self.__verify(results):
                    return DetectionResults(
                        [self.__parse(file[i], x) for i, x in enumerate(results)]
                    )
            raise ValueError("file not supported")
        except Exception as ex:
            raise ex

    @staticmethod
    def __verify(
        val: list[dict[str, Any]] | list[list[dict[str, Any]]],
    ) -> TypeIs[list[dict]]:
        return len(val) == 0 or isinstance(val[0], dict)

    @staticmethod
    def __parse(
        file: str | Image.Image | None,
        result: list[dict[str, Any]],
    ) -> DetectionResult:
        if len(result) == 0:
            raise ValueError()
        try:
            real = next((x for x in result if x.get("label") == "human"))
            if isinstance(real, dict):
                real_score = real.get("score")
            ai = next((x for x in result if x.get("label") == "ai"))
            if isinstance(ai, dict):
                ai_score = ai.get("score")

            if not isinstance(real_score, float):
                raise ValueError(f"expected float. got {type(real_score)}")
            if not isinstance(ai_score, float):
                raise ValueError(f"expected float. got {type(ai_score)}")

            if isinstance(file, Image.Image | None):
                return DetectionResult(real_score, ai_score)
            return DetectionResult(real_score, ai_score, file)

        except Exception as ex:
            raise ex


class AiDetectorDeepfakeDet(AiDetector):
    def __init__(self):
        self.__detector = pipeline(
            task="image-classification",
            model="buildborderless/CommunityForensics-DeepfakeDet-ViT",
            device=0 if torch.cuda.is_available() else -1,
        )

    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> DetectionResults:
        try:
            if isinstance(file, str | Image.Image):
                results = self.__detector(file)
                if self.__verify(results):
                    return DetectionResults([self.__parse(file, results)])
            elif isinstance(file, list):
                results = self.__detector(file)
                if not self.__verify(results):
                    return DetectionResults(
                        [self.__parse(file[i], x) for i, x in enumerate(results)]
                    )
            raise ValueError("file not supported")
        except Exception as ex:
            raise ex

    @staticmethod
    def __verify(
        val: list[dict[str, Any]] | list[list[dict[str, Any]]],
    ) -> TypeIs[list[dict]]:
        return len(val) == 0 or isinstance(val[0], dict)

    @staticmethod
    def __parse(
        file: str | Image.Image | None,
        result: list[dict[str, Any]],
    ) -> DetectionResult:
        if len(result) == 0:
            raise ValueError()
        try:
            ai = next((x for x in result if x.get("label") == "LABEL_0"))
            if isinstance(ai, dict):
                ai_score = ai.get("score")

            if not isinstance(ai_score, float):
                raise ValueError(f"expected float. got {type(ai_score)}")

            if isinstance(file, Image.Image | None):
                return DetectionResult(1 - ai_score, ai_score)
            return DetectionResult(1 - ai_score, ai_score, file)

        except Exception as ex:
            raise ex


DETECTORS = {
    "legekka": AiDetectorLegekka,
    "saltacc": AiDetectorSaltacc,
    "deepfakedet": AiDetectorDeepfakeDet,
}


def parse_mode(s: str) -> AiDetector:
    s = s.lower()
    if s not in DETECTORS:
        raise ValueError(
            f'unknown mode "{s}". must be one of [{','.join(DETECTORS.keys())}]'
        )
    return DETECTORS[s]()
