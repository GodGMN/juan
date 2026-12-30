"""Integration checks against a running Juan GPU server."""
import argparse
import http.client
import json
from concurrent.futures import ThreadPoolExecutor

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8080)
args = parser.parse_args()


def post(body, path="/v1/systemone", expected=200):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    response = conn.getresponse()
    data = json.loads(response.read())
    conn.close()
    if response.status != expected:
        raise RuntimeError(data)
    return data


def decisions(value, count=8):
    questions = {
        str(i): {"type": "noul", "instructions": f"¿El número {i} es igual a {value if i == 0 else i}?"}
        for i in range(count)
    }
    result = post({"state": "Números", "questions": questions})
    assert result["usage"]["output_tokens"] == count
    answers = result["answers"]
    return [answers[str(i)]["noul"] for i in range(count)]


# Changing a sibling of equal token length leaves all other positions unchanged.
a, b = decisions(0), decisions(9)
assert a[0] != b[0] and a[1:] == b[1:], (a, b)
with ThreadPoolExecutor(max_workers=4) as pool:
    assert list(pool.map(decisions, [9, 0, 0, 9])) == [b, a, a, b]
assert len(decisions(0, 17)) == 17
same = {"type": "noul", "instructions": "¿El agua es líquida a 20 grados?"}
copies = post({"state": "Agua", "questions": {str(i): same for i in range(8)}})
assert len({v["noul"] for v in copies["answers"].values()}) == 1
native = [{"id": str(i), "lang": lang, "type": "bool", "question": text}
          for i, (lang, text) in enumerate([
              ("es", "¿Madrid está en España?"), ("es", "¿Madrid está en Francia?"),
              ("en", "Is Madrid in Spain?"), ("en", "Is Madrid in France?"),
              ("es", "¿Madrid está en España?")])]
results = post({"questions": native}, "/v1/decide")["results"]
assert [results[str(i)]["value"] for i in range(5)] == [True, False, True, False, True], results
print("Sibling isolation, concurrent requests, 17 questions, duplicates and mixed languages passed")


def ticket(i):
    key = f"caller-{i}"
    payload = {"state": "Madrid. " * (1 + i), "questions": {
        key: {"type": "noul", "instructions": native[i % 2]["question"]},
    }}
    if i == 7:
        payload["state"] = "x " * 5000
        return post(payload, expected=422)["detail"]
    data = post(payload, "/v1/decide" if i % 3 else "/v1/systemone")
    assert list(data["answers"]) == [key]
    assert data["usage"]["output_tokens"] == 1
    return data["answers"][key]["noul"] >= 0.5, data["usage"]["input_tokens"]


serial = list(map(ticket, range(16)))
assert "4096" in serial[7] and serial[0][0] != serial[1][0], serial
with ThreadPoolExecutor(max_workers=16) as pool:
    assert list(pool.map(ticket, list(range(16)) * 3)) == serial * 3
print("Cross-request labels, token accounting and oversized prompt isolation passed")
