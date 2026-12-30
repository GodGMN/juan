"""Turn Juan v5 multiple-choice prompts into linked, labelled verification questions."""
import argparse
import json
import random
from pathlib import Path

if __package__:
    from .joint_head import LABELS, schemas
else:
    from joint_head import LABELS, schemas


def expand(group, rng):
    lang, context, items = group
    if len(items) > 1:
        return group
    prompt, (keys, target) = items[0]
    # Sample subsets independently of the answer, including the unknown option.
    letters = [LABELS[k] for k in keys]
    expanded = list(items)
    for count in rng.sample(range(1, len(keys)), min(len(keys)-1, rng.randint(1, 4))):
        subset = sorted(rng.sample(letters, count))
        names = ", ".join(subset)
        if lang == "es":
            text = f"Pregunta: ¿Está la respuesta correcta a la primera pregunta entre estas opciones ({names})?\nOpciones: SI, NO"
            tokens = [2, 1]
        else:
            text = f"Question: Is the correct answer to the first question among these options ({names})?\nOptions: YES, NO"
            tokens = [0, 1]
        expanded.append((text, (tokens, int(letters[target] not in subset))))
    return lang, context, expanded


def select(path, rng):
    natural, pool = [], {"en": [], "es": []}
    seen = set()
    for lang, context, items in schemas(path):
        if not context:
            continue
        key = " ".join(context.split(": ", 1)[-1].lower().split())
        if key in seen:
            continue
        seen.add(key)
        group = (lang, context, items)
        if len(items) > 1:
            natural.append(group)
        elif items[0][1][0][0] == LABELS.index("A"):
            pool[lang].append(group)
    chosen = natural[:]
    for lang in pool:
        chosen.extend(rng.sample(pool[lang], 550-sum(g[0]==lang for g in natural)))
    rng.shuffle(chosen)
    return [expand(group, rng) for group in chosen]


def write(path, groups):
    with path.open("x") as f:
        for _, context, items in groups:
            for prompt, (keys, target) in items:
                messages = [{"role":"user", "content":context+"\n\n"+prompt},
                            {"role":"assistant", "content":LABELS[keys[target]]}]
                print(json.dumps({"messages":messages}, ensure_ascii=False), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    selected = select(args.data, random.Random(42))
    write(args.output, selected)
    assert list(schemas(args.output)) == selected
