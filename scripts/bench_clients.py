"""Measure independent closed-loop HTTP clients on the Juan ticket workload."""
import argparse
import concurrent.futures
import http.client
import json
import statistics
import threading
import time

from bench_tickets import body

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--clients", type=int, default=8)
parser.add_argument("--requests", type=int, default=1000)
args = parser.parse_args()
if not 1 <= args.clients <= args.requests:
    parser.error("require 1 <= clients <= requests")

payloads = []
for i in range(args.requests):
    key = f"ticket-{i}"
    data = json.loads(body(20 + i))
    data["questions"][key] = data["questions"].pop("team")
    payloads.append((key, json.dumps(data, ensure_ascii=False).encode()))
started = []
barrier = threading.Barrier(args.clients + 1, action=lambda: started.append(time.perf_counter()), timeout=60)


def run(worker):
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    samples = []
    try:
        for i in [worker, *range(worker, args.requests, args.clients)]:
            key, payload = payloads[i]
            start = time.perf_counter()
            conn.request("POST", "/v1/systemone", payload, {"Content-Type": "application/json"})
            response = conn.getresponse()
            result = json.loads(response.read())
            if response.status != 200 or list(result["answers"]) != [key] or result["usage"]["output_tokens"] != 1:
                raise RuntimeError(i, result)
            samples.append(((time.perf_counter()-start)*1000, result["usage"]["input_tokens"]))
            if len(samples) == 1:
                barrier.wait()
        return samples[1:]
    finally:
        conn.close()


with concurrent.futures.ThreadPoolExecutor(args.clients) as pool:
    jobs = [pool.submit(run, i) for i in range(args.clients)]
    barrier.wait()
    samples = [sample for job in jobs for sample in job.result()]
    seconds = time.perf_counter() - started[0]
ms, tokens = zip(*samples)
print(json.dumps(dict(clients=args.clients, requests=len(ms), seconds=seconds,
                      decisions_per_second=len(ms)/seconds, mean_tokens=statistics.mean(tokens),
                      median_ms=statistics.median(ms), p95_ms=sorted(ms)[(len(ms)*95-1)//100])))
