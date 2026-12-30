"""Continue the v5 LoRA and joint classifier from a completed head-only fit."""
import argparse
import json
import random
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .joint_head import JointHead, LABELS, MappedEmbedding, encode, schemas
else:
    from joint_head import JointHead, LABELS, MappedEmbedding, encode, schemas


def decision_loss(head, hidden, lm, tokens, questions):
    # Keep the native valid-token mass meaningful with an auxiliary vocabulary loss.
    logits = lm(hidden).float()
    prior = logits.index_select(1, tokens)
    pairs = [(i, k) for i, (_, (keys, _)) in enumerate(questions) for k in keys]
    owner, labels = torch.tensor(pairs, device=hidden.device).T
    target = torch.tensor([keys[t] for _, (keys, t) in questions], device=hidden.device)
    allowed = torch.zeros_like(prior, dtype=torch.bool)
    allowed[owner, labels] = True
    scores = head(hidden.float(), prior.masked_fill(~allowed, -torch.inf), labels, owner)
    return F.cross_entropy(scores, target) + 0.2 * F.cross_entropy(logits, tokens[target])


def training_indices(groups, report):
    held = set(report["validation_indices"])
    if (len(held) != report["validation_states"] or not held <= set(range(len(groups)))
            or len(groups) - len(held) != report["training_states"]):
        raise ValueError("Invalid head validation split")
    return [i for i in range(len(groups)) if i not in held]


def train(data, adapter, fit, output):
    from peft import PeftModel
    from train_juan_qwen4 import (AutoTokenizer, SYS_ES, SYS_EN, single_token_id,
        load_qwen4_int8_frozen_bf16_active, get_text_backbone_and_head)
    from export_joint import export

    torch.manual_seed(42)
    groups = sorted(schemas(data), key=lambda g: -len(g[2]))
    indices = training_indices(groups, json.loads((fit/"report.json").read_text()))
    saved = torch.load(fit/"joint.pt", map_location="cpu", weights_only=True)
    if saved["labels"] != LABELS:
        raise ValueError("Wrong head vocabulary")
    device = torch.device("cuda")
    head = JointHead(saved["hidden"])
    head.load_state_dict(saved["state"])
    head.to(device).train()
    model = "Qwen/Qwen4-35B-A3B"
    rev = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
    tok = AutoTokenizer.from_pretrained(model, revision=rev, trust_remote_code=True)
    tokens = torch.tensor([single_token_id(tok, k) for k in LABELS], device=device)
    encoded = {i: encode(tok, groups[i], {"es": SYS_ES, "en": SYS_EN}) for i in indices}
    indices.sort(key=lambda i: len(encoded[i][0]))
    chunks = [indices[i:i+16] for i in range(0, len(indices), 16)]
    random.Random(42).shuffle(chunks)
    output.mkdir()
    base = load_qwen4_int8_frozen_bf16_active(model, rev, device, embedding_cls=MappedEmbedding)
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft = PeftModel.from_pretrained(base, adapter, is_trainable=True).train()
    backbone, lm = get_text_backbone_and_head(peft)
    params = [p for name, p in peft.named_parameters() if p.requires_grad and "lora_" in name]
    if not params or len(params) != sum(p.requires_grad for p in peft.parameters()):
        raise ValueError("Expected only trainable LoRA weights on the backbone")
    opt = torch.optim.AdamW([{"params": params, "lr": 5e-6},
                             {"params": head.parameters(), "lr": 2e-5}], foreach=False)
    for step, chunk in enumerate(chunks, 1):
        opt.zero_grad(set_to_none=True)
        longest = len(encoded[chunk[-1]][0])
        batch = max(1, min(4, 640 // longest))
        total = 0.
        for start in range(0, len(chunk), batch):
            ids = chunk[start:start+batch]
            x = torch.zeros(len(ids), longest, dtype=torch.long, device=device)
            mask = torch.zeros_like(x)
            for j, i in enumerate(ids):
                seq = encoded[i][0]
                x[j, :len(seq)] = torch.tensor(seq, device=device)
                mask[j, :len(seq)] = 1
            state = backbone(input_ids=x, attention_mask=mask, use_cache=False, return_dict=True)
            loss = sum(decision_loss(head, state.last_hidden_state[j, encoded[i][1]],
                                     lm, tokens, groups[i][2]) for j, i in enumerate(ids)) / len(chunk)
            loss.backward()
            total += loss.detach().item()
            del state, loss
        if step == 1 and not any(p.grad is not None and p.grad.abs().max().item() > 0 for p in params):
            raise RuntimeError("LoRA received no gradients")
        torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1., error_if_nonfinite=True)
        opt.step()
        print(f"step {step}/{len(chunks)} loss={total:.4f}", flush=True)
        if step == 1 or step % 100 == 0 or step == len(chunks):
            path = output / ("final" if step == len(chunks) else f"step-{step}")
            peft.save_pretrained(path, save_embedding_layers=False)
            torch.save(dict(state={k: v.cpu() for k, v in head.state_dict().items()}, labels=LABELS, hidden=saved["hidden"]), path/"joint.pt")
            export(path/"joint.pt", path/"joint.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "adapter", "fit", "output"):
        parser.add_argument(name, type=Path)
    train(**vars(parser.parse_args()))
