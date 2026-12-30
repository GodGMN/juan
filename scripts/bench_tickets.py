"""Time 1,000 sequential decisions on ten rotating messages with unique IDs."""
import argparse
import collections
import http.client
import json
import statistics
import time

CASES = [
    "Me habéis cobrado dos veces, devolvedme el segundo pago.",
    "He olvidado la contraseña y no puedo entrar en la aplicación.",
    "¿Cuánto cuesta el plan para empresas de cincuenta empleados?",
    "Necesito la factura del último mes para mi gestoría.",
    "Al guardar el documento se cierra la ventana y pierdo los cambios.",
    "Queremos contratar diez licencias, ¿podéis enviarme una oferta?",
    "Quiero cambiar la tarjeta que se usa en los pagos mensuales.",
    "No me llega el correo para verificar mi cuenta.",
    "¿Puedo probar el producto antes de comprarlo?",
    "No puedo descargar mis archivos desde ayer por la tarde.",
]


def body(i):
    return json.dumps({
        "model": "jev-latest",
        "state": {"ticket": 10000 + i, "message": CASES[i % len(CASES)]},
        "questions": {"team": {
            "type": "choice",
            "instructions": "¿Qué equipo debe gestionar esta solicitud?",
            "criteria": {"billing": "Facturación y pagos", "tech": "Soporte técnico", "sales": "Ventas"},
        }},
    }, ensure_ascii=False).encode()


def decide(client, payload):
    client.request("POST", "/v1/systemone", payload, {"Content-Type": "application/json"})
    response = client.getresponse()
    data = json.loads(response.read())
    if response.status != 200 or data["usage"]["output_tokens"] != 1:
        raise RuntimeError(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    client.request("GET", "/health")
    print(client.getresponse().read().decode(), flush=True)
    for i in range(20):
        decide(client, body(i))
    payloads = [body(i) for i in range(20, 1020)]
    ms, tokens = [], []
    labels = collections.Counter()
    start = time.perf_counter()
    for payload in payloads:
        t = time.perf_counter()
        data = decide(client, payload)
        ms.append((time.perf_counter() - t) * 1000)
        tokens.append(data["usage"]["input_tokens"])
        labels[data["answers"]["team"]["choice"]] += 1
    elapsed = time.perf_counter() - start
    client.close()
    print(json.dumps(dict(requests=len(ms), seconds=elapsed, decisions_per_second=len(ms)/elapsed,
                          median_ms=statistics.median(ms), p95_ms=sorted(ms)[949],
                          mean_input_tokens=statistics.mean(tokens), labels=labels)))


if __name__ == "__main__":
    main()
