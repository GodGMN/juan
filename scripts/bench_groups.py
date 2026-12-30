"""Measure eight separate decisions vs eight questions sharing one ticket."""
import argparse
import http.client
import json
import statistics
import time

questions = [
    "¿Hay un cobro duplicado?", "¿Pide un reembolso?",
    "¿Es un problema técnico?", "¿Quiere contratar el servicio?",
    "¿Está escrito en español?", "¿Solicita una factura?",
    "¿Se menciona la contraseña?", "¿Hay una petición de ayuda?",
]


def call(names, ticket):
    body = json.dumps({
        "state": {"id": ticket, "message": "Me habéis cobrado dos veces el mes de abril. Por favor, devolvedme el segundo cargo."},
        "questions": {q: {"type": "noul", "instructions": q} for q in names},
    })
    client.request("POST", "/v1/systemone", body, {"Content-Type": "application/json"})
    response = client.getresponse()
    data = json.loads(response.read())
    if response.status != 200 or data["usage"]["output_tokens"] != len(names):
        raise RuntimeError(data)
    return [data["answers"][q]["noul"] for q in names]


parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--tickets", type=int, help="Override number of measured tickets")
parser.add_argument("--output", type=argparse.FileType("x"), help="Record probabilities and elapsed time as JSON lines")
parser.add_argument("--grouped-only", action="store_true", help="Run 125 batches of 8 after warmup")
args = parser.parse_args()
if args.tickets is not None and args.tickets < 1:
    parser.error("tickets must be positive")
client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
tickets = args.tickets or (125 if args.grouped_only else 12)
times = {8: []} if args.grouped_only else {1: [], 8: []}
flips = 0
max_delta = 0
for i in range(tickets + 1):
    results = {}
    order = [1, 8] if i % 2 else [8, 1]
    for size in ([8] if args.grouped_only else order):
        start = time.perf_counter()
        results[size] = [p for j in range(0, 8, size) for p in call(questions[j:j+size], i)]
        elapsed = time.perf_counter() - start
        if i:
            times[size].append(elapsed)
            if args.output:
                print(json.dumps(dict(ticket=i, size=size, seconds=elapsed, probabilities=results[size])),
                      file=args.output, flush=True)
    if i and not args.grouped_only:
        for a, b in zip(results[1], results[8]):
            flips += (a >= 0.5) != (b >= 0.5)
            max_delta = max(max_delta, abs(a - b))
for size, samples in times.items():
    print(size, "per request,", statistics.mean(samples) * 1000, "ms per ticket")
if args.grouped_only:
    print(tickets * 8, "decisions in", sum(times[8]), "seconds")
else:
    print("Changed decisions", flips, "of", tickets * 8, "max probability delta", max_delta)
