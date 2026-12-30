"""Build bilingual head training data with explicit unknowns and multi-hop comparisons."""
import argparse
import json
import random
from pathlib import Path

if __package__:
    from .build_joint import expand, schemas, write
else:
    from build_joint import expand, schemas, write


def normalize(text):
    return " ".join(text.casefold().split())


def synthetic(rng, lang):
    es = lang == "es"
    a, b, c, d = rng.sample(range(100, 1000), 4)
    if rng.randrange(2):
        # A and D both precede B. Their relative order is unknown.
        edges = [(a, b), (b, c), (d, b)]
        rng.shuffle(edges)
        facts = [f"El envío {x} llegó antes que el {y}." if es else
                 f"Shipment {x} arrived before {y}." for x, y in edges]
        queries = []
        for x, y, target in [(a,c,0), (c,d,1), (a,d,2), (b,a,1), (b,c,0)]:
            if rng.randrange(2):
                x, y = y, x
                if target != 2:
                    target = 1-target
            queries.append((f"¿Llegó el envío {x} antes que el {y}?" if es else
                            f"Did shipment {x} arrive before {y}?", target))
    else:
        n, m = rng.sample(range(2, 60), 2)
        facts = ([f"La caja {a} contiene {n} piezas.", f"La caja {b} contiene {m} piezas.",
                  f"No se ha contado el contenido de la caja {c}."] if es else
                 [f"Box {a} contains {n} parts.", f"Box {b} contains {m} parts.",
                  f"The contents of box {c} have not been counted."])
        rng.shuffle(facts)
        queries = []
        for x, y, minimum in [(a,b,n+m), (a,b,n+m+1), (a,c,n+m), (b,c,m), (b,c,n+m+1)]:
            known = {a:n, b:m, c:0}
            target = 0 if known[x]+known[y] >= minimum else (2 if c in (x,y) else 1)
            if rng.randrange(2):
                x, y = y, x
            queries.append((f"¿Hay al menos {minimum} piezas entre las cajas {x} y {y}?" if es else
                            f"Do boxes {x} and {y} together contain at least {minimum} parts?", target))
    items = []
    for question, target in rng.sample(queries, rng.randint(1, 5)):
        prompt = (f"Pregunta: {question}\nOpciones: SI, NO, ? (usa ? si falta información, es ambiguo o no aplica)"
                  if es else f"Question: {question}\nOptions: YES, NO, ? (use ? if information is missing, ambiguous, or none applies)")
        items.append((prompt, ([2 if es else 0, 1, 3], target)))
    return lang, ("Contexto: " if es else "Context: ") + " ".join(facts), items


def build(data, evaluation, size, rng):
    seen = {normalize(row["context"]) for row in json.loads(evaluation.read_text())}
    groups = []
    for group in schemas(data):
        _, context, items = group
        key = normalize(context.partition(": ")[2])
        if not key or key in seen:
            continue
        seen.add(key)
        if items[0][1][0][0] == 4 and rng.random() < 0.5:
            group = expand(group, rng)
        groups.append(group)
    if len(groups) > size:
        raise ValueError("Requested size is smaller than the source corpus")
    print(len(groups), "source contexts,", size-len(groups), "synthetic contexts")
    while len(groups) < size:
        group = synthetic(rng, rng.choice(["en", "es"]))
        key = normalize(group[1].partition(": ")[2])
        if key not in seen:
            seen.add(key)
            groups.append(group)
    rng.shuffle(groups)
    return groups


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "evaluation", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    groups = build(args.data, args.evaluation, 11000, random.Random(42))
    write(args.output, groups)
    if list(schemas(args.output)) != groups:
        raise ValueError("Generated schemas did not round-trip")
