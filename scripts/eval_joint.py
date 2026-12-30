"""Run held-out joint schemas through Blood, using a local JSONL and fit report."""
import argparse
import http.client
import json
import re
import time
from pathlib import Path

from joint_head import LABELS, schemas


def request(group):
    lang, ctx, items = group
    payload = {"context": ctx.split(": ",1)[1], "questions": []}
    gold = []
    for i, (prompt, (keys, answer)) in enumerate(items):
        question, choices = prompt.rsplit("\nOpciones:" if lang=="es" else "\nOptions:",1)
        spec = dict(id=str(i),lang=lang,question=question.split(": ",1)[1])
        kind = "bool"
        if choices.startswith("\n"):
            kind = "choice"
            opts = re.split(r"\n[A-J?]\) ", choices)[1:]
            if len(opts)!=len(keys):
                raise ValueError(f"Bad options for {question}")
            spec["choices"] = opts[:-1] if keys[-1]==3 else opts
        spec["type"] = kind + ("_abstain" if keys[-1]==3 else "")
        payload["questions"].append(spec)
        label = LABELS[keys[answer]]
        gold.append("SI" if label == "YES" else label)
    return payload, gold


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--port",type=int,default=8080)
    args = p.parse_args()
    groups = sorted(schemas(args.data),key=lambda g:-len(g[2]))
    conn = http.client.HTTPConnection("127.0.0.1",args.port,timeout=180)
    conn.request("GET","/health")
    health = json.loads(conn.getresponse().read())
    print(health,flush=True)
    count = correct = abstentions = 0
    with args.output.open("x") as f:
        for i in json.loads(args.report.read_text())["validation_indices"]:
            body, gold = request(groups[i])
            start = time.perf_counter()
            conn.request("POST","/v1/decide",json.dumps(body),{"Content-Type":"application/json"})
            response = conn.getresponse()
            data = json.loads(response.read())
            if response.status != 200:
                raise RuntimeError(i,data)
            elapsed = time.perf_counter()-start
            answers = data["results"]
            assert len(answers)==len(gold)
            raw = [answers[str(j)]["raw"] for j in range(len(gold))]
            correct += sum(a==b for a,b in zip(raw,gold))
            abstentions += sum(r["abstained"] for r in answers.values())
            count += len(gold)
            print(json.dumps(dict(index=i,expected=gold,raw=raw,seconds=elapsed,results=answers)),file=f,flush=True)
    print(correct,count,abstentions)
