"""Generate Clef-2 probabilities for the training split, without sending gold answers."""
import argparse
import hashlib
import http.client
import json
import math
import random
import re
from pathlib import Path

def request(group):
    if __package__:
        from .joint_head import LABELS
    else:
        from joint_head import LABELS
    lang, context, items = group
    questions = {}
    for i, (prompt, (keys, _)) in enumerate(items):
        question, choices = prompt.split(": ", 1)[1].rsplit("\nOpciones:" if lang == "es" else "\nOptions:", 1)
        if choices.startswith("\n"):
            criteria = dict(re.findall(r"^([A-J?])\) (.*?)(?=\n[A-J?]\) |\Z)", choices, re.M | re.S))
        else:
            criteria = {LABELS[k]: LABELS[k] for k in keys}
            if "?" in criteria:
                criteria["?"] = ("Información insuficiente, ambigua o ninguna opción aplica"
                                 if lang == "es" else "Insufficient information, ambiguous or none applies")
        if list(criteria) != [LABELS[k] for k in keys]:
            raise ValueError("Unexpected options")
        questions[f"q{i}"] = dict(type="choice", instructions=question, criteria=criteria)
    return dict(state={"context": context.split(": ", 1)[1]}, questions=questions)


def probabilities(payload, answers):
    result = []
    for key, question in payload["questions"].items():
        probs = answers[key]["probabilities"]
        if (set(probs) != set(question["criteria"]) or not all(0 <= p <= 1 for p in probs.values())
                or not math.isclose(sum(probs.values()), 1, abs_tol=1e-4)):
            raise ValueError("Bad teacher distribution")
        result.append(probs)
    return result


def prepare(data, dest):
    if __package__:
        from .joint_head import schemas
    else:
        from joint_head import schemas
    groups = sorted(schemas(data), key=lambda g: -len(g[2]))
    indices = list(range(len(groups)))
    random.Random(42).shuffle(indices)
    if len(indices) != 11000:
        raise ValueError("Expected large fit split")
    with dest.open("x") as f:
        for i in indices[1000:]:
            payload = request(groups[i])
            print(json.dumps([i, payload], ensure_ascii=False), file=f)


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def generate(src, dest, port):
    done = {}
    if dest.exists():
        for line in dest.read_text().splitlines():
            i, key, _ = json.loads(line)
            done[i] = key
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    with dest.open("a") as out, src.open() as inputs:
        for line in inputs:
            i, payload = json.loads(line)
            key = digest(payload)
            if i in done:
                if key != done[i]:
                    raise ValueError("Teacher input changed")
                continue
            conn.request("POST", "/v1/systemone", json.dumps(payload, ensure_ascii=False).encode(),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            if response.status != 200:
                raise RuntimeError(i, body)
            print(json.dumps([i, key, probabilities(payload, body["answers"])]), file=out, flush=True)
    conn.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "generate"])
    p.add_argument("src", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--port", type=int, default=18767)
    args = p.parse_args()
    if args.mode == "prepare":
        prepare(args.src, args.dest)
    else:
        generate(args.src, args.dest, args.port)
