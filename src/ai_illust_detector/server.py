import base64
import binascii
import io
import json
from dataclasses import asdict
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from itertools import batched

from numpy.ma import isin
from PIL import Image, UnidentifiedImageError
from PIL.ImageFile import ImageFile
from rich import print

from ai_illust_detector import AiDetector, DetectionResult, parse_mode


class DetectHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, detector: AiDetector, **kwargs):
        self.__detector = detector
        self.__batch_size: int | None = kwargs.get("batch_size", None)
        if isinstance(self.__batch_size, int) and self.__batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        super().__init__(*args, **kwargs)

    def do_POST(self):
        if self.path != "/detect":
            self.send_error(404, "Not Found")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "Empty request body")
            return

        try:
            raw_body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(raw_body)
            items = payload["images"]
            if not isinstance(items, list):
                raise ValueError("expected list of b64 images.")

            images = []
            filenames = []
            for item in items:
                b64_str = item["data"] if isinstance(item, dict) else item
                filename = (
                    item.get("filename", None) if isinstance(item, dict) else None
                )

                if "," in b64_str:
                    b64_str = b64_str.split(",", 1)[1]

                image_bytes = base64.b64decode(b64_str, validate=True)

                img = Image.open(io.BytesIO(image_bytes))
                img.load()
                images.append(img)
                filenames.append(filename)
        except json.JSONDecodeError, KeyError:
            self.send_error(400, "Malformed request")
            return
        except binascii.Error:
            self.send_error(400, "Invalid Base64 string")
            return
        except UnidentifiedImageError:
            self.send_error(400, "Image can't be open and identified")
            return

        # Expecting detect to return results from images in order
        result = self.__detector.detect(images)  # ty: ignore[invalid-argument-type]

        if self.__batch_size is None:
            response = {"results": []}
            for x, filename in zip(result.results, filenames, strict=True):
                if filename is None:
                    response["results"].append(
                        {"real_score": x.real_score, "ai_score": x.ai_score}
                    )
                else:
                    response["results"].append(
                        {
                            "filename": filename,
                            "real_score": x.real_score,
                            "ai_score": x.ai_score,
                        }
                    )
        else:
            response = {"results": []}
            for batch in batched(
                zip(result.results, filenames, strict=True), self.__batch_size
            ):
                for x, filename in batch:
                    if filename is None:
                        response["results"].append(
                            {"real_score": x.real_score, "ai_score": x.ai_score}
                        )
                    else:
                        response["results"].append(
                            {
                                "filename": filename,
                                "real_score": x.real_score,
                                "ai_score": x.ai_score,
                            }
                        )

        response_bytes = json.dumps(response).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)


def run_server(**kwargs):
    addr = kwargs["host"]
    port = kwargs["port"]

    mode: str = kwargs["mode"]
    detector = parse_mode(mode)

    print(f"Server started at {addr}:{port}")
    print("=" * 67)

    handler = partial(DetectHandler, detector=detector)
    HTTPServer((addr, port), handler).serve_forever()
