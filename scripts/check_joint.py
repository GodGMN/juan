"""Integration checks against a running Juan v5 joint server."""
import argparse
import concurrent.futures
import http.client
import json
import math


def call(questions=None, context=""):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=180)
    try:
        if questions is None:
            conn.request("GET", "/health")
        else:
            body = json.dumps(dict(context=context, questions=questions))
            conn.request("POST", "/v1/decide", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = json.loads(response.read())
        assert response.status == 200, data
        if questions is None:
            return data
        answers = data["results"]
        assert list(answers)==[q["id"] for q in questions], data
        for r in answers.values():
            assert math.isclose(sum(r["probs"].values()), 1, abs_tol=.001), r
            assert 0 <= r["valid_mass"] <= 1, r
            assert r["probs"][r["raw"]] == max(r["probs"].values()), r
        return answers
    finally:
        conn.close()


def ticket(city):
    qs = [dict(id=str(i), type="bool", lang="es", question=f"¿El tren va a {name}?")
          for i,name in enumerate(["Madrid","París","Madrid"])]
    return call(qs, f"El destino del tren de las ocho de la mañana en el billete número 87321 es {city}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    health = call()
    assert health["joint_head"] and not health["continuous_batching"], health
    ref = {city:ticket(city) for city in ("Madrid", "París")}
    for city, values in ref.items():
        expected = ["SI","NO","SI"] if city == "Madrid" else ["NO","SI","NO"]
        assert [r["raw"] for r in values.values()] == expected, values
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        cities = ["París", "Madrid", "Madrid", "París"]
        for city, result in zip(cities, pool.map(ticket, cities)):
            assert result == ref[city], (city, result)
    qs = [dict(id=str(i),type="bool",lang="en",question="Is the user's name Alex?")
          for i in range(9)]
    call(qs, "My name is Alex.")
    call([qs[0],dict(id="score",lang="en",type="score",question="Is the review positive?"),
          qs[1],dict(id="es",lang="es",type="bool",question="¿La reseña es positiva?")],
         "I love it!")
    call(qs[:2], "The user is Alex. " * 135)
    print("Joint API, concurrency, mixed schemas, chunk boundaries and output normalization passed")
