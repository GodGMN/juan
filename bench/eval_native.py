"""Measure single-token predictions and abstentions on the Juan OOD set."""
import argparse
import collections
import http.client
import json
import math
from pathlib import Path
import statistics
import time

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8080)
parser.add_argument("--output", type=argparse.FileType("x"), help="Write one JSON line per example")
parser.add_argument("--per-task", type=int, help="Limit examples per task for smoke tests")
parser.add_argument("--dataset", type=Path, default=Path(__file__).with_name("eval_ood_811.json"))
parser.add_argument("--full", action="store_true", help="Include model probabilities for calibration")
parser.add_argument("--require-tag", help="Require a specific server calibration tag")
args = parser.parse_args()
client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
client.request("GET", "/health")
health = client.getresponse().read().decode()
print(health, flush=True)
if args.require_tag and json.loads(health).get("calibration_tag") != args.require_tag:
    raise RuntimeError("Unexpected calibration profile")
rows = json.loads(args.dataset.read_text())
tasks = collections.defaultdict(list)
for row in rows:
    group = tasks[row["task"]]
    if args.per_task and len(group) >= args.per_task:
        continue
    question = {k: row[k] for k in ("type", "lang", "question")}
    question["id"] = "p"
    if row["type"].startswith("choice"):
        question["choices"] = [v for k, v in sorted(row["criteria"].items()) if k != "?"]
    payload = json.dumps({"context": row["context"], "questions": [question]})
    start = time.perf_counter()
    client.request("POST", "/v1/decide", payload, {"Content-Type": "application/json"})
    response = client.getresponse()
    data = json.loads(response.read())
    elapsed = (time.perf_counter() - start) * 1000
    if response.status != 200:
        raise RuntimeError(row["id"], data)
    result = data["results"]["p"]
    expected = "SI" if row["expected"] == "YES" else row["expected"]
    if args.output:
        entry = dict(id=row["id"], task=row["task"], expected=expected,
                     raw=result["raw"], abstained=result["abstained"], ms=elapsed)
        if args.full:
            entry["result"] = result
        print(json.dumps(entry), file=args.output, flush=True)
    group.append((result["raw"] == expected, result["abstained"], elapsed))
    if len(group) % 50 == 0:
        print(row["task"], len(group), flush=True)
client.close()
tasks["all"] = [item for group in tasks.values() for item in group]
for name, group in tasks.items():
    correct, abstained, ms = zip(*group)
    print(json.dumps(dict(task=name, n=len(group), correct=sum(correct), abstained=sum(abstained),
                          median_ms=statistics.median(ms), p95_ms=sorted(ms)[math.ceil(.95*len(ms))-1])))
