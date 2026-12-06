from abc import abstractmethod
import json
from dataclasses import dataclass
from typing import Any, TypeIs
from PIL import Image
import torch
from transformers import pipeline, ViTForImageClassification, ViTImageProcessor


class DetectionResult:
    def __init__(
        self,
        file: str | Image.Image | None,
        result: list[dict[str, Any]],
    ):
        if len(result) == 0:
            raise ValueError()
        try:
            self.file = file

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

            self.real_score = real_score
            self.ai_score = ai_score

        except Exception as ex:
            raise ex

    def __repr__(self):
        return json.dumps(self.to_dict())

    def __str__(self):
        return json.dumps(self.to_dict(), indent=4)

    def to_dict(self):
        return {
            "file": self.file,
            "result": {"real": self.real_score, "ai": self.ai_score},
        }


class AiDetector:
    @abstractmethod
    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> list[DetectionResult]:
        pass


class AiDetectorBroad(AiDetector):
    def __init__(self):
        self.__detector = pipeline(
            task="image-classification",
            model="legekka/AI-Anime-Image-Detector-ViT",
            device=0 if torch.cuda.is_available() else -1,
        )

    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> list[DetectionResult]:
        try:
            if isinstance(file, str | Image.Image):
                results = self.__detector(file)
                if self.__verify(results):
                    return [DetectionResult(file, results)]
            elif isinstance(file, list):
                results = self.__detector(file)
                if not self.__verify(results):
                    return [DetectionResult(file[i], x) for i, x in enumerate(results)]
            raise ValueError("file not supported")
        except Exception as ex:
            raise ex

    @staticmethod
    def __verify(
        val: list[dict[str, Any]] | list[list[dict[str, Any]]],
    ) -> TypeIs[list[dict]]:
        return len(val) == 0 or isinstance(val[0], dict)


class AiDetectorFine(AiDetector):
    def __init__(self):
        self.__model = ViTForImageClassification.from_pretrained(
            "buildborderless/CommunityForensics-DeepfakeDet-ViT"
        )
        self.__processor = ViTImageProcessor.from_pretrained(
            "buildborderless/CommunityForensics-DeepfakeDet-ViT"
        )

    def detect(
        self, file: str | list[str] | Image.Image | list[Image.Image]
    ) -> list[DetectionResult]:
        try:
            if isinstance(file, str):
                img = Image.open(file)
                return [self.__process(img)]
            elif isinstance(file, list):
                results = []
                for path in file:
                    results.append(self.__process(path))

                return results
            raise ValueError("file not supported")
        except Exception as ex:
            raise ex

    def __process(self, file: str | Image.Image) -> DetectionResult:
        img = file if isinstance(file, Image.Image) else Image.open(file)
        inputs = self.__processor(img, return_tensors="pt")
        outputs = self.__model(**inputs)
        ai_prob = torch.sigmoid(outputs.logits).item()

        return DetectionResult(file)
