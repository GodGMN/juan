"""Experimental joint schema head for frozen Juan v5. Training only."""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

LABELS = ["YES", "NO", "SI", "?"] + list("ABCDEFGHIJ")


def schemas(path):
    groups = defaultdict(dict)
    for i, line in enumerate(path.read_text().splitlines()):
        user, answer = json.loads(line)["messages"][-2:]
        body, gold = user["content"], answer["content"]
        lang = "es" if body.startswith(("Contexto: ", "Pregunta: ")) else "en"
        question = "Pregunta: " if lang == "es" else "Question: "
        options = "\nOpciones:" if lang == "es" else "\nOptions:"
        context, _, tail = body.rpartition("\n\n" + question)
        prompt = question + tail if context else body
        desc = prompt.rsplit(options, 1)[-1]
        if desc.startswith("\n"):
            keys = re.findall(r"^([A-J?])\) ", desc, re.M)
        else:
            keys = desc.split(" (")[0].strip().split(", ")
        if (not prompt.startswith(question) or options not in prompt or len(keys) < 2
                or len(set(keys)) != len(keys) or not set(keys).issubset(LABELS) or gold not in keys):
            raise ValueError(f"Unsupported v5 schema at line {i+1}")
        # A missing state does not imply the same case.
        group = groups[lang, context, None if context else i]
        value = ([LABELS.index(k) for k in keys], keys.index(gold))
        if group.setdefault(prompt, value) != value:
            raise ValueError("Conflicting targets for one question")
    for (lang, context, _), group in groups.items():
        items = list(group.items())
        for start in range(0, len(items), 8):
            yield lang, context, items[start:start+8]


def encode(tok, schema, systems):
    lang, context, questions = schema
    ids, positions = [], []
    def append(text):
        ids.extend(tok.encode(text, add_special_tokens=False))
    append(f"<|im_start|>system\n{systems[lang]}<|im_end|>\n")
    for i, (prompt, _) in enumerate(questions):
        prefix = context + "\n\n" if not i and context else ""
        append(f"<|im_start|>user\n{prefix}{prompt}<|im_end|>\n<|im_start|>assistant\n<think></think>")
        positions.append(len(ids)-1)
        if i+1 < len(questions):
            append("<|im_end|>\n")
    return ids, positions


class JointHead(nn.Module):
    """Attention over all valid question-option pairs within a single state."""
    def __init__(self, hidden, width=128):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, width))
        self.label = nn.Embedding(len(LABELS), width)
        self.score = nn.Linear(1, width)
        self.mix = nn.TransformerEncoderLayer(width, 4, 2*width, dropout=0., batch_first=True, norm_first=True)
        self.delta = nn.Linear(width, 1)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, hidden, prior, labels, owner):
        # No positional embedding here. Reordering candidates must permute scores.
        centered = F.log_softmax(prior, dim=-1)[owner, labels]
        x = self.query(hidden)[owner] + self.label(labels) + self.score(centered[:, None])
        correction = self.delta(self.mix(x.unsqueeze(0))[0]).squeeze(-1)
        return prior.index_put((owner, labels), prior[owner, labels] + correction)


def features(hidden, output_rows, questions):
    labels, owner, gold = [], [], []
    for i, (_, (keys, target)) in enumerate(questions):
        owner.extend([i]*len(keys))
        labels.extend(keys)
        gold.append(keys[target])
    labels, owner, gold = map(torch.tensor, (labels, owner, gold))
    hidden = hidden.detach().float().cpu()
    prior = torch.full((len(questions), len(LABELS)), -torch.inf)
    prior[owner, labels] = (hidden[owner] * output_rows[labels]).sum(-1)
    return hidden, prior, labels, owner, gold


class MappedEmbedding(nn.Module):
    """Keep safetensors CPU views and reproduce v5 INT8 rounding on selected rows."""
    def __init__(self, num_embeddings, embedding_dim, device):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        # Qwen4 routes indices using ngram_embedding.weight.device.
        self.register_buffer("weight", torch.empty(0, device=device), persistent=False)
        self.shards = {}

    def load_shard(self, offset, weights):
        self.shards[offset] = weights

    def forward(self, indices):
        ids = indices.flatten().cpu()
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.num_embeddings):
            raise IndexError("Invalid n-gram ID")
        values = torch.empty(ids.numel(), self.embedding_dim, dtype=torch.float32)
        loaded = 0
        for offset, shard in self.shards.items():
            pos = ((ids >= offset) & (ids < offset + len(shard))).nonzero().flatten()
            if len(pos):
                values[pos] = shard.index_select(0, ids[pos] - offset).float()
                loaded += len(pos)
        if loaded != ids.numel():
            raise ValueError("Incomplete n-gram table")
        values = values.to(indices.device)
        scale = values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.
        quant = (values / scale).round().clamp(-127, 127).to(torch.bfloat16)
        return (quant * scale.to(torch.bfloat16)).view(*indices.shape, self.embedding_dim)


@torch.no_grad()
def extract(adapter, groups, cache, batch_size=1):
    from peft import PeftModel
    from train_juan_qwen4 import (AutoTokenizer, SYS_ES, SYS_EN, single_token_id,
        load_qwen4_int8_frozen_bf16_active, get_text_backbone_and_head)
    model = "Qwen/Qwen4-35B-A3B"
    rev = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    tok = AutoTokenizer.from_pretrained(model, revision=rev, trust_remote_code=True)
    base = load_qwen4_int8_frozen_bf16_active(model, rev, torch.device("cuda"), embedding_cls=MappedEmbedding)
    frozen = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    backbone, lm = get_text_backbone_and_head(frozen)
    rows = lm.weight[[single_token_id(tok, k) for k in LABELS]].float().cpu()
    encoded = [encode(tok, g, {"es": SYS_ES, "en": SYS_EN}) for g in groups]
    order = sorted(range(len(groups)), key=lambda i: len(encoded[i][0]))
    for start in range(0, len(groups), batch_size):
        indices = order[start:start+batch_size]
        longest = len(encoded[indices[-1]][0])
        if longest > 4096:
            raise ValueError(f"Schema {indices[-1]} exceeds Juan context")
        x = torch.zeros(len(indices), longest, dtype=torch.long, device="cuda")
        mask = torch.zeros_like(x)
        for j, i in enumerate(indices):
            ids = encoded[i][0]
            x[j, :len(ids)] = torch.tensor(ids, device=x.device)
            mask[j, :len(ids)] = 1
        state = backbone(input_ids=x, attention_mask=mask, use_cache=False, return_dict=True)
        for j, i in enumerate(indices):
            batch = features(state.last_hidden_state[j, encoded[i][1]], rows, groups[i][2])
            torch.save(batch, cache / f"{i:06}.pt")
        if start % 20 == 0 or start + batch_size >= len(groups):
            print("extracted", start+len(indices), flush=True)


def train(cache, output, epochs):
    train_files(sorted(cache.glob("*.pt")), output, epochs)


def train_files(paths, output, epochs, teacher=None, weight=0.):
    samples = [torch.load(f, weights_only=True) for f in paths]
    if not samples:
        raise ValueError("Empty feature cache")
    if teacher is not None:
        if not 0 < weight <= 1:
            raise ValueError("Invalid teacher weight")
        for path, sample in zip(paths, samples):
            soft = teacher[int(path.stem)]
            prior, gold = sample[1], sample[-1]
            if (soft.shape != prior.shape or not torch.all(soft >= 0)
                    or not torch.allclose(soft.sum(1), torch.ones(len(gold)), atol=1e-4)
                    or torch.any(soft[~torch.isfinite(prior)] != 0)):
                raise ValueError(f"Bad teacher probabilities at {path}")
        samples = [(*s[:-1], (1-weight)*F.one_hot(s[-1], len(LABELS)).float()
                    + weight*teacher[int(p.stem)]) for p,s in zip(paths,samples)]
    torch.manual_seed(42)
    rng = random.Random(42)
    net = JointHead(samples[0][0].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4)
    for epoch in range(epochs):
        rng.shuffle(samples)
        for start in range(0, len(samples), 16):
            chunk = samples[start:start+16]
            opt.zero_grad()
            for *inputs, target in chunk:
                logits = net(*inputs)
                # Masked options have zero target mass. Avoid 0 * -inf in soft CE.
                if teacher is not None:
                    logits = logits.masked_fill(torch.isneginf(logits), torch.finfo(logits.dtype).min)
                loss = F.cross_entropy(logits, target)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                (loss / len(chunk)).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
        print("epoch", epoch+1, flush=True)
    with output.open("xb") as f:
        torch.save(dict(state=net.state_dict(), labels=LABELS, hidden=net.query[1].in_features), f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("inspect", "extract"):
        p = sub.add_parser(name)
        p.add_argument("data", type=Path)
        if name == "extract":
            p.add_argument("adapter")
            p.add_argument("cache", type=Path)
            p.add_argument("--limit", type=int)
            p.add_argument("--batch-size", type=int, default=1, choices=range(1, 17))
    p = sub.add_parser("train")
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if args.action == "train":
        if args.epochs < 1:
            parser.error("epochs must be positive")
        train(args.cache, args.output, args.epochs)
    else:
        groups = list(schemas(args.data))
        groups.sort(key=lambda g: -len(g[2]))
        print(len(groups), "states,", sum(len(g[2]) for g in groups), "questions,",
              sum(len(g[2]) > 1 for g in groups), "multi-question states", flush=True)
        if args.action == "extract":
            args.cache.mkdir()
            extract(args.adapter, groups[:args.limit], args.cache, args.batch_size)
