"""Exercise the image path using the same text and contrasting image bytes."""

import base64
import io
import json
import time
import urllib.request
from urllib.error import HTTPError

from PIL import Image

url = "http://127.0.0.1:8080"
for _ in range(90):
    try:
        health = json.load(urllib.request.urlopen(url + "/health", timeout=3))
        print(health, flush=True)
        assert health["images"]
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("no image server")


def image(color, fmt):
    buf = io.BytesIO()
    Image.new("RGB", (320, 288), color).save(buf, fmt)
    return base64.b64encode(buf.getvalue()).decode()


def call(pictures):
    body = {
        "state": "Look at the image.",
        "questions": {
            "color": {
                "type": "choice",
                "instructions": "What is the dominant color of the image?",
                "criteria": {"red": "red", "blue": "blue"},
            }
        },
    }
    if pictures is not None:
        body["images"] = pictures
    req = urllib.request.Request(
        url + "/v1/systemone",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        result = json.load(urllib.request.urlopen(req, timeout=120))
    except HTTPError as e:
        print(e.code, e.read(), flush=True)
        raise
    print(result, flush=True)
    return result


red = [image("red", "PNG")]
blue = ["data:image/jpeg;base64," + image("blue", "JPEG")]
a = call(red)
b = call(blue)
c = call(red)
assert a["answers"]["color"]["choice"] == "red"
assert b["answers"]["color"]["choice"] == "blue"
assert a == c
for invalid in [["broken"], red + blue]:
    try:
        call(invalid)
    except HTTPError as e:
        assert e.code in (400, 422)
    else:
        raise AssertionError("invalid image accepted")
assert call(None)["usage"]["input_tokens"] < a["usage"]["input_tokens"]
print("vision smoke passed")
