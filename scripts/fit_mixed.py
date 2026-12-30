"""Fit an anchored 70/30 natural/synthetic head on native IQ3 features."""
from collections import defaultdict
from pathlib import Path
import random
import sys

import torch
from torch.nn import functional as F
from fit_reasoning_pilot import JointHead, LABELS, examples, export


def logits(net, x, prior, keys):
    # One independent schema per batch element. No attention across cases.
    valid = prior.gather(1,keys)
    z = net.query(x)[:,None,:]+net.label(keys)+net.score(valid.log_softmax(1).unsqueeze(-1))
    return valid+net.delta(net.mix(z)).squeeze(-1)


def pack(net, samples):
    hidden, prior, keys, _, targets = zip(*samples)
    args = torch.cat(hidden),torch.cat(prior),torch.stack(keys)
    match = args[2]==torch.cat(targets)[:,None]
    if not (match.sum(1)==1).all():
        raise ValueError("Invalid training label")
    with torch.no_grad():
        original = logits(net,*args)
        for i,(*inputs,_) in enumerate(samples[:12]):
            torch.testing.assert_close(original[i],net(*inputs)[0,keys[i]],atol=1e-5,rtol=1e-5)
    return tuple(t.cuda() for t in (*args, match.long().argmax(1), original))


def train(root):
    torch.manual_seed(706)
    rng = random.Random(706)
    saved = torch.load(root/"joint.pt",map_location="cpu",weights_only=True)
    if saved["labels"] != LABELS:
        raise ValueError("Wrong checkpoint")
    net = JointHead(2048)
    net.load_state_dict(saved["state"])
    net.eval()
    training = examples(root/"v6pilot",net,180,lambda r:int(r["id"].split("-")[2])<15)
    training += examples(root/"mixed",net,620)
    buckets = defaultdict(list)
    for sample in training:
        buckets[len(sample[2])].append(sample)
    data = [pack(net,items) for items in buckets.values()]
    print(torch.cuda.get_device_name(),[len(d[0]) for d in data])
    net.cuda().train()
    opt = torch.optim.AdamW(net.parameters(),lr=1e-4)
    for epoch in range(3):
        batches=[]
        for i,group in enumerate(data):
            batches.extend((i,idx) for idx in torch.randperm(len(group[0])).split(16))
        rng.shuffle(batches)
        total=0.
        for i,idx in batches:
            x,prior,keys,gold,original = (t[idx.to(t.device)] for t in data[i])
            opt.zero_grad(set_to_none=True)
            out = logits(net,x,prior,keys)
            # Anchor the full distribution where the original classifier was right.
            keep = original.argmax(1)==gold
            kl = F.kl_div((out/2).log_softmax(1),(original/2).softmax(1),reduction="none").sum(1)
            loss = F.cross_entropy(out,gold)+4*(keep*kl).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(idx)
        print(epoch+1,total/len(training))
    saved["state"] = net.cpu().state_dict()
    with (root/"mixed.pt").open("xb") as f:
        torch.save(saved,f)
    export(root/"mixed.pt",root/"mixed.bin")


if __name__=="__main__":
    train(Path(sys.argv[1]))
