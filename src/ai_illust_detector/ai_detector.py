from typing import Any
from PIL import Image
import torch
from transformers import pipeline


class DetectionResult:
    def __init__(self, result: list[dict[str, Any]] | list[list[dict[str, Any]]]):
        pass


class AiDetector:
    def __init__(self):
        pass

    def detect(self, file: str | list[str] | Image.Image | list[Image.Image]):
        detector = pipeline(
            task="image-classification",
            model="legekka/AI-Anime-Image-Detector-ViT",
            device=0 if torch.cuda.is_available() else -1,
        )

        results = detector(file)
        return results
