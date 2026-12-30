"""Update only Juan's final joint classifier from single-question native features."""
import json
import random
import struct
from pathlib import Path

import torch
from torch.nn import functional as F

from joint_head import JointHead, LABELS
from export_joint import TOKEN_IDS, export


def examples(root, head, count=432, select=None):
    rows = json.loads((root/"cases.json").read_text())
    baseline = [json.loads(s) for s in (root/"base.jsonl").read_text().splitlines()]
    result = []
    with (root/"states.bin").open("rb") as f, torch.no_grad():
        for row, ref in zip(rows, baseline, strict=True):
            # Older native captures used YES for English affirmative answers.
            observed = ref["result"]["probs"]
            def api_label(label):
                return "SI" if label == "YES" and "SI" in observed else label
            if row["id"] != ref["id"] or api_label(row["expected"]) != ref["expected"]:
                raise ValueError("Wrong baseline order")
            n, = struct.unpack("<i",f.read(4))
            if n not in (2,3):
                raise ValueError("Wrong number of choices")
            keys = [TOKEN_IDS.index(k) for k in struct.unpack(f"<{n}i",f.read(n*4))]
            scores = torch.tensor(struct.unpack(f"<{n}d",f.read(n*8)))
            hidden = torch.frombuffer(bytearray(f.read(8192)),dtype=torch.float32).reshape(1,2048)
            prior = torch.full((1,len(LABELS)),-torch.inf)
            prior[0,keys] = scores
            inputs = (hidden,prior,torch.tensor(keys),torch.zeros(n,dtype=torch.long))
            # Verify row alignment and C++/Torch parity before training.
            temperature = 2.445347 if n==3 else 3.161903
            probs = (head(*inputs)[0,keys]/temperature).softmax(0)
            expected = torch.tensor([observed[api_label(LABELS[k])] for k in keys])
            torch.testing.assert_close(probs,expected,rtol=0,atol=.0002)
            if row["task"].startswith("train-") and (select is None or select(row)):
                result.append((*inputs,torch.tensor([LABELS.index(row["expected"])])))
        if f.read(1) or len(result)!=count:
            raise ValueError("Bad capture size")
    return result


def fit(root, checkpoint):
    torch.manual_seed(705)
    rng = random.Random(705)
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if saved["labels"] != LABELS:
        raise ValueError("Wrong label set")
    net = JointHead(2048)
    net.load_state_dict(saved["state"])
    samples = examples(root, net.eval())
    net.train()
    optimizer = torch.optim.AdamW(net.parameters(),lr=1e-4)
    for epoch in range(3):
        rng.shuffle(samples)
        total = 0.
        for start in range(0,len(samples),16):
            batch = samples[start:start+16]
            optimizer.zero_grad(set_to_none=True)
            for *inputs, target in batch:
                loss = F.cross_entropy(net(*inputs),target)
                total += loss.item()
                (loss/len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
        print(epoch+1,total/len(samples))
    saved["state"] = net.state_dict()
    with (root/"pilot.pt").open("xb") as f:
        torch.save(saved,f)
    export(root/"pilot.pt",root/"pilot.bin")


if __name__=="__main__":
    import sys
    fit(Path(sys.argv[1]),Path(sys.argv[2]))
