from dataclasses import asdict
from PIL.ImageFile import ImageFile
from ai_illust_detector import AiDetector, parse_mode
import io
from PIL import Image
from PIL import UnidentifiedImageError
import binascii
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from functools import partial
from rich import print


class DetectHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, detector: AiDetector, **kwargs):
        self.__detector = detector
        super().__init__(*args, **kwargs)

    def do_POST(self):
        if self.path != "/detect":
            self.send_error(404, "Not Found")
            return

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            self.send_error(400, "Empty request body")
            return

        img: ImageFile
        try:
            raw_body = self.rfile.read(content_length).decode("utf-8")
            payload = json.loads(raw_body)
            b64_string = payload["image"]

            if "," in b64_string:
                b64_string = b64_string.split(",", 1)[1]

            image_bytes = base64.b64decode(b64_string, validate=True)

            img = Image.open(io.BytesIO(image_bytes))
            img.load()  # Force-load and validate pixel data immediately
        except json.JSONDecodeError, KeyError:
            self.send_error(400, "Expected JSON object with an 'image' key")
            return
        except binascii.Error:
            self.send_error(400, "Invalid Base64 string")
            return
        except UnidentifiedImageError:
            self.send_error(400, "Decoded bytes are not a valid image")
            return

        result = self.__detector.detect(img)

        # 4. Return JSON response
        response_bytes = json.dumps(asdict(result)).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)


def run_server(**kwargs):
    addr = "127.0.0.1"
    port = 6767

    mode: str = kwargs["mode"]
    detector = parse_mode(mode)

    print(f"Server started at {addr}:{port}")

    handler = partial(DetectHandler, detector=detector)
    HTTPServer(("127.0.0.1", port), handler).serve_forever()
