"""Fit the Juan head with a disjoint context validation split."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from export_joint import export
from joint_head import JointHead, LABELS, schemas, train_files


def metrics(logits, gold):
    probs = logits.softmax(-1)
    return dict(n=len(gold), correct=int((logits.argmax(-1)==gold).sum()),
                nll=float(F.cross_entropy(logits, gold)),
                brier=float(((probs-F.one_hot(gold, len(LABELS)))**2).sum(-1).mean()))


@torch.no_grad()
def evaluate(net, examples):
    base, trained, labels = [], [], []
    for *inputs, target in examples:
        base.append(inputs[1])
        trained.append(net(*inputs))
        labels.append(target)
    return {name: metrics(torch.cat(pred), torch.cat(labels))
            for name, pred in (("prior",base),("joint",trained))}


def fit(data, cache, out, validation=100, teacher_path=None, weight=0., partial=False):
    groups = sorted(schemas(data), key=lambda g: -len(g[2]))
    if not 0 < validation < len(groups) or len({ctx for _,ctx,_ in groups}) != len(groups):
        raise ValueError("Expected unique contexts and nonempty training and validation splits")
    indices = list(range(len(groups)))
    random.Random(42).shuffle(indices)
    teacher = None
    if teacher_path:
        from clef_teacher import digest, probabilities, request
        teacher = {}
        expected = set(indices[validation:])
        for line in teacher_path.read_text().splitlines():
            i, key, rows = json.loads(line)
            if i not in expected or i in teacher:
                raise ValueError("Teacher split mismatch")
            payload = request(groups[i])
            if digest(payload) != key or len(rows) != len(payload["questions"]):
                raise ValueError("Teacher schema mismatch")
            probabilities(payload, {f"q{j}": {"probabilities": r} for j,r in enumerate(rows)})
            teacher[i] = torch.tensor([[row.get(k, 0.) for k in LABELS] for row in rows], dtype=torch.float32)
        teacher_count = len(teacher)
        if partial and teacher:
            for i in expected - teacher.keys():
                labels = [keys[a] for _, (keys, a) in groups[i][2]]
                teacher[i] = F.one_hot(torch.tensor(labels), len(LABELS)).float()
        if set(teacher) != expected:
            raise ValueError("Incomplete teacher output")
    elif weight:
        raise ValueError("Missing teacher file")
    out.mkdir()
    training = []
    held = []
    for pos, index in enumerate(indices):
        path = cache / f"{index:06}.pt"
        sample = torch.load(path, weights_only=True)
        items = groups[index][2]
        labels = [keys[answer] for _, (keys, answer) in items]
        if labels != sample[-1].tolist() or not torch.isfinite(sample[0]).all():
            raise ValueError(f"Bad feature cache at {index}")
        if pos < validation:
            held.append(sample)
        else:
            training.append(path)
    checkpoint = out/"joint.pt"
    train_files(sorted(training), checkpoint, 3, teacher, weight)
    saved = torch.load(checkpoint, weights_only=True)
    net = JointHead(saved["hidden"])
    net.load_state_dict(saved["state"])
    net.eval()
    report = {"teacher_states":teacher_count if teacher else 0, "teacher_weight":weight, "training_states":len(training), "training_questions":sum(len(groups[i][2]) for i in indices[validation:]),
              "validation_states":validation, "validation":evaluate(net, held),
              "validation_indices":indices[:validation]}
    export(checkpoint, out/"joint.bin")
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["validation"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data","cache","output"):
        p.add_argument(name, type=Path)
    p.add_argument("--validation-states", type=int, default=100)
    p.add_argument("--teacher", type=Path)
    p.add_argument("--weight", type=float, default=0.)
    p.add_argument("--partial", action="store_true", help="Use gold only for contexts without teacher predictions")
    args = p.parse_args()
    fit(args.data,args.cache,args.output,args.validation_states,args.teacher,args.weight,args.partial)
