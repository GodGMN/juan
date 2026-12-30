"""Integration checks for Qwen4 packed MoE and continuous scheduling."""
import argparse
import concurrent.futures
import http.client
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8080)
args = parser.parse_args()


def post(payload, path="/v1/decide", expected=200):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    try:
        conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        assert response.status == expected, data
        return data
    finally:
        conn.close()


def questions(first, count):
    places = [first] + ["España", "Francia"] * count
    items = [dict(id=str(i), type="bool", lang="es", question=f"¿Madrid está en {country}?")
             for i, country in enumerate(places[:count])]
    data = post({"context": "Madrid es la capital de España y se encuentra en la península ibérica.", "questions": items})["results"]
    return [data[str(i)] for i in range(count)]


a = questions("España", 8)
b = questions("Italia", 8)
assert a[0]["value"] and not b[0]["value"]
assert all(x["probs"] == y["probs"] for x, y in zip(a[1:], b[1:])), (a, b)
assert [x["value"] for x in questions("España", 17)] == [True] + [True, False]*8
print("Sibling isolation and 17 questions passed")


def ticket(i):
    key = f"caller-{i}"
    payload = {"state": "Madrid. " * (1+i), "questions": {
        key: {"type": "noul", "instructions": "¿Madrid está en España?" if i%2 else "¿Madrid está en Francia?"},
    }}
    if i == 7:
        payload["state"] = "x " * 5000
        return post(payload, "/v1/systemone", 422)["detail"]
    data = post(payload, "/v1/systemone" if i%3 else "/v1/decide")
    assert list(data["answers"]) == [key] and data["usage"]["output_tokens"] == 1
    return data["answers"][key]["noul"] >= .5, data["usage"]["input_tokens"]


serial = list(map(ticket, range(16)))
assert "4096" in serial[7] and serial[0][0] != serial[1][0], serial
with concurrent.futures.ThreadPoolExecutor(16) as pool:
    assert list(pool.map(ticket, list(range(16))*2)) == serial*2
print("Concurrent labels, usage and oversized request isolation passed")
