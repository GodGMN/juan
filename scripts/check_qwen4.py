"""Check the Qwen4 single-token path across language and caller changes."""
import argparse
import concurrent.futures
import http.client
import json
import math

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8080)
args = parser.parse_args()


def request(lang, text, key):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    try:
        question = dict(id=key, type="bool", lang=lang, question=text)
        conn.request("POST", "/v1/decide", json.dumps({"questions": [question]}),
                          {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        assert response.status == 200 and list(data["results"]) == [key], data
        result = data["results"][key]
        assert math.isclose(sum(result["probs"].values()), 1, abs_tol=1e-6), result
        return result
    finally:
        conn.close()


cases = [("en", "Is Madrid in Spain?", True), ("es", "¿Madrid está en Francia?", False),
         ("es", "¿Madrid está en España?", True), ("en", "Is Madrid in France?", False)]
reference = []
for lang, text, expected in cases:
    result = request(lang, text, "reference")
    assert result["value"] is expected, result
    reference.append(result)
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    order = [2, 1, 0, 3, 0, 1, 2, 3]
    calls = [pool.submit(request, *cases[i][:2], f"client-{j}") for j, i in enumerate(order)]
    for i, call in zip(order, calls):
        result = call.result()
        assert result["raw"] == reference[i]["raw"], result
        for key, value in reference[i]["probs"].items():
            assert math.isclose(result["probs"][key], value, abs_tol=1e-5), result
print("Qwen4 English and Spanish prefix restores, probabilities and per-client routing passed")


def grouped(city):
    payload = {
        "context": f"El destino del tren de las ocho de la mañana en el billete número 87321 es {city}.",
        "questions": [
            {"id": str(i), "lang": "es", "type": "bool", "question": f"¿El tren va a {name}?"}
            for i, name in enumerate(["Madrid", "París", "Madrid"])
        ],
    }
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
    try:
        conn.request("POST", "/v1/decide", json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        assert response.status == 200, data
        answers = data["results"]
        assert answers["0"]["probs"] == answers["2"]["probs"], answers
        return [answers[str(i)]["value"] for i in range(3)]
    finally:
        conn.close()


assert grouped("Madrid") == [True, False, True]
assert grouped("París") == [False, True, False]
assert grouped("Madrid") == [True, False, True]
print("Shared context, duplicate questions and context replacement passed")
