"""Paired, held-out accuracy and uncertainty metrics for the native reasoning pilot."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def score(before,after):
    a = [r for r in before if not r["task"].startswith("train-")]
    if len(a)!=480 or len({r["id"] for r in a})!=480:
        raise ValueError("Missing or repeated holdouts")
    groups = defaultdict(list)
    for x,y in zip(a,after,strict=True):
        if any(x[k]!=y[k] for k in ("id","expected","task")):
            raise ValueError("Holdout mismatch")
        if x["result"]["valid_mass"]!=y["result"]["valid_mass"]:
            raise ValueError("Backbone mismatch")
        for group in [x["task"],"synthetic" if x["task"].startswith("test-") else "natural","all"]:
            groups[group].append((x,y))
    def metrics(rows):
        correct = lambda r: r["raw"]==r["expected"]
        result = dict(n=len(rows),correct=sum(map(correct,rows)),
                      abstentions=sum(r["raw"]=="?" for r in rows),
                      missed_unknown=sum(r["expected"]=="?" and r["raw"]!="?" for r in rows),
                      false_unknown=sum(r["expected"]!="?" and r["raw"]=="?" for r in rows))
        triples = Counter()
        for r in rows:
            if r["task"].startswith("test-"):
                triples[r["id"].rsplit("-",1)[0]] += int(correct(r))
        if triples:
            result.update(triples=len(triples),perfect=sum(v==3 for v in triples.values()))
        return result
    summary = {}
    for name,pairs in sorted(groups.items()):
        x,y = zip(*pairs)
        gains = [int(j["raw"]==j["expected"])-int(i["raw"]==i["expected"]) for i,j in pairs]
        summary[name] = dict(before=metrics(x),after=metrics(y),fixed=gains.count(1),lost=gains.count(-1))
    return summary


if __name__=="__main__":
    import sys
    root = Path(sys.argv[1])
    print(json.dumps(score(*([json.loads(s) for s in (root/f"{f}.jsonl").read_text().splitlines()]
                             for f in ("base","after"))),indent=2))
