import json
import math
import os
import time
import urllib.request
from urllib.error import HTTPError

url = "http://127.0.0.1:" + os.getenv("JUAN_PORT", "8080")
for attempt in range(120):
    try:
        print(json.load(urllib.request.urlopen(url + "/health", timeout=3)), flush=True)
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("Juan failed to start")


def call(body):
    req = urllib.request.Request(
        url + "/v1/systemone",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    return json.load(urllib.request.urlopen(req, timeout=120))


req = {
    "model": "clef-2",
    "state": {"message": "The sky is blue."},
    "questions": {
        "color": {
            "type": "choice",
            "instructions": "What color is the sky?",
            "criteria": {"red": "red", "blue": "blue"},
        },
        "yes": {"type": "noul", "instructions": "The sky is blue."},
        "rating": {
            "type": "score",
            "instructions": "How blue is the sky?",
            "criteria": ["not blue", "blue"],
        },
    },
}
result = call(req)
print(result, flush=True)
assert result["usage"]["output_tokens"] == 0
for k in ["color", "rating"]:
    p = result["answers"][k]["probabilities"]
    assert math.isclose(sum(p.values()), 1, abs_tol=0.0002)
assert 0 <= result["answers"]["yes"]["noul"] <= 1
if os.getenv("CLEF_REAL"):
    assert result["answers"]["color"]["choice"] == "blue"
    assert result["answers"]["yes"]["noul"] > 0.5
    red = call(dict(req, state={"message": "The sky is red."}))
    print(red, flush=True)
    assert red["answers"]["color"]["choice"] == "red"
    assert call(req) == result
try:
    call(dict(req, images=["unsupported"]))
    raise AssertionError("media accepted")
except HTTPError as err:
    assert err.code == 400
for route in ["/v1/models", "/v1/config"]:
    with urllib.request.urlopen(url + route, timeout=5) as response:
        payload = json.load(response)
    if route == "/v1/models":
        assert payload["models"][0]["name"] == "clef-2"
    else:
        assert payload["model"] == "clef-2" and payload["limits"]["max_choices"] == 255
if os.getenv("CLEF_REAL"):
    long_request = {
        "model": "clef-2",
        "state": {"memo": "Datos de prueba. " * 180 + "La clave del pedido es LIMA."},
        "questions": {
            "clave": {
                "type": "choice",
                "instructions": "¿Cuál es la clave del pedido?",
                "criteria": {"LIMA": "LIMA", "ROMA": "ROMA", "BALI": "BALI"},
            }
        },
    }
    spanish = call(long_request)
    print(spanish, flush=True)
    assert spanish["usage"]["input_tokens"] > 640
    assert spanish["answers"]["clave"]["choice"] == "LIMA"
    assert call(req) == result
