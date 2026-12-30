#!/usr/bin/env python3
"""
Train Juan v5 on Qwen/Qwen4-35B-A3B with:
- Exact Qwen4 effort='off' ChatML layout (<|im_start|>assistant\n<think></think><ANS><|im_end|>)
- Sliced-position lm_head (computes 248k-vocab logits ONLY on the 2 supervised positions: answer + <|im_end|>)
- Exact differentiable 1-token proper scoring loss:
    CE(answer + <|im_end|>) + lambda_brier * Brier(softmax(valid_candidate_logits), gold)
- LoRA targeted strictly to attention, linear-attention, and shared-expert projections
  (never touching the 256 routed experts or vision tower)
- Built-in OOD 811-query evaluation with exact logprobs, temperature calibration, ECE, NLL, Brier & coverage@95%.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
try:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeForCausalLM,
        Qwen4MoeTextRotaryEmbedding,
    )
except ImportError:
    Qwen4MoeForCausalLM = None
    Qwen4MoeTextRotaryEmbedding = None

SYS_ES = "Eres un motor de decisiones. Responde exactamente un único token de las opciones permitidas."
SYS_EN = "You are a decision engine. Reply with exactly one token from the allowed options."
LETTERS = "ABCDEFGHIJ"


def infer_valid_tokens(user_text: str, answer: str) -> list[str]:
    if "Opciones: SI, NO, ?" in user_text:
        return ["SI", "NO", "?"]
    if "Opciones: SI, NO" in user_text:
        return ["SI", "NO"]
    if "Options: YES, NO, ?" in user_text:
        return ["YES", "NO", "?"]
    if "Options: YES, NO" in user_text:
        return ["YES", "NO"]
    if "1, 2, 3, 4, 5" in user_text:
        return ["1", "2", "3", "4", "5"]

    opts = []
    for line in user_text.splitlines():
        m = re.match(r"^([A-J])\)\s+", line.strip())
        if m:
            opts.append(m.group(1))
        elif line.strip().startswith("?)"):
            opts.append("?")
    if opts and answer in opts:
        return opts
    if answer in ("YES", "NO"):
        return ["YES", "NO"]
    if answer in ("SI", "NO"):
        return ["SI", "NO"]
    return list(dict.fromkeys(opts + [answer])) if opts else [answer]


def render_qwen4_prefix(messages: list[dict[str, str]]) -> str:
    parts = []
    for m in messages:
        role = m["role"]
        if role in ("system", "user"):
            parts.append(f"<|im_start|>{role}\n{m['content']}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n<think></think>")
    return "".join(parts)


def single_token_id(tok: Any, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"Expected single token for {text!r}, got {ids}")
    return ids[0]


def prepare_examples(
    jsonl_path: Path,
    tok: Any,
    eos_id: int,
    max_seq_len: int,
) -> list[dict[str, Any]]:
    tok_cache: dict[str, int] = {}

    def tid(s: str) -> int:
        if s not in tok_cache:
            tok_cache[s] = single_token_id(tok, s)
        return tok_cache[s]

    examples = []
    skipped = 0
    with jsonl_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = row["messages"]
            user_msg = next(m["content"] for m in msgs if m["role"] == "user")
            ans = next(m["content"] for m in msgs if m["role"] == "assistant").strip()
            prefix = render_qwen4_prefix(msgs)
            prefix_ids = tok.encode(prefix, add_special_tokens=False)
            try:
                ans_id = tid(ans)
                valid_strs = infer_valid_tokens(user_msg, ans)
                valid_ids = [tid(v) for v in valid_strs]
            except ValueError:
                skipped += 1
                continue
            if ans_id not in valid_ids:
                valid_ids.append(ans_id)
            seq = prefix_ids + [ans_id, eos_id]
            if len(seq) > max_seq_len:
                skipped += 1
                continue
            examples.append(
                {
                    "input_ids": seq,
                    "ans_pos": len(prefix_ids) - 1,  # hidden state predicting ans_id
                    "eos_pos": len(prefix_ids),      # hidden state predicting eos_id
                    "ans_id": ans_id,
                    "valid_ids": valid_ids,
                    "gold_valid_idx": valid_ids.index(ans_id),
                }
            )
    print(f"Prepared {len(examples)} examples from {jsonl_path.name} (skipped {skipped})", flush=True)
    return examples


def find_lora_targets(model: torch.nn.Module) -> list[str]:
    """Select exact module names inside language_model (attention, linear-attention, shared_expert)."""
    want_suffixes = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    }
    found: set[str] = set()
    shared_count = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if "vision" in name or "visual" in name or "mtp" in name or ".experts." in name:
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in want_suffixes:
            found.add(leaf)
        elif "shared_expert" in name and leaf in ("gate_proj", "up_proj", "down_proj"):
            found.add(leaf)
            shared_count += 1
    targets = sorted(found)
    print(f"LoRA target leaf names (language_model only): {targets} (shared_expert modules={shared_count})", flush=True)
    return targets


class Int8LinearFn(torch.autograd.Function):
    """Memory-exact BF16 linear with frozen per-row INT8 weights (0 extra saved weight memory)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
        w = w_q.to(x.dtype) * w_s
        out = F.linear(x, w)
        ctx.save_for_backward(w_q, w_s)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        w_q, w_s = ctx.saved_tensors
        w = w_q.to(grad_output.dtype) * w_s
        grad_x = grad_output @ w
        return grad_x, None, None


def int8_linear(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor) -> torch.Tensor:
    return Int8LinearFn.apply(x, w_q, w_s)


class Int8Experts(nn.Module):
    """Frozen per-row INT8 routed experts using sorted token dispatch (1 GPU-CPU sync per layer)."""

    def __init__(self, num_experts: int, hidden_dim: int, intermediate_dim: int, act_fn: Any, device: torch.device):
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.register_buffer("gate_up_q", torch.empty(num_experts, 2 * intermediate_dim, hidden_dim, dtype=torch.int8, device=device))
        self.register_buffer("gate_up_s", torch.empty(num_experts, 2 * intermediate_dim, 1, dtype=torch.bfloat16, device=device))
        self.register_buffer("down_q", torch.empty(num_experts, hidden_dim, intermediate_dim, dtype=torch.int8, device=device))
        self.register_buffer("down_s", torch.empty(num_experts, hidden_dim, 1, dtype=torch.bfloat16, device=device))

    @torch.no_grad()
    def load_bf16_weight(self, kind: str, w_bf16: torch.Tensor) -> None:
        w_f = w_bf16.float()
        scale = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.clamp(torch.round(w_f / scale), -127.0, 127.0).to(torch.int8)
        s = scale.to(torch.bfloat16)
        if kind == "gate_up_proj":
            self.gate_up_q.copy_(q)
            self.gate_up_s.copy_(s)
        elif kind == "down_proj":
            self.down_q.copy_(q)
            self.down_s.copy_(s)
        else:
            raise ValueError(f"Unknown expert weight {kind}")

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        T, K = top_k_index.shape
        with torch.no_grad():
            flat_experts = top_k_index.reshape(-1)
            flat_token_idx = torch.arange(T, device=hidden_states.device).unsqueeze(1).expand(T, K).reshape(-1)
            sort_idx = torch.argsort(flat_experts, stable=False)
            sorted_token_idx = flat_token_idx.index_select(0, sort_idx)
            counts = torch.bincount(flat_experts, minlength=self.num_experts)[: self.num_experts].tolist()

        sorted_weights = top_k_weights.reshape(-1).index_select(0, sort_idx).to(hidden_states.dtype)
        sorted_x = hidden_states.index_select(0, sorted_token_idx)

        out_chunks: list[torch.Tensor] = []
        offset = 0
        for eidx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            end = offset + cnt
            x_e = sorted_x[offset:end]
            gu = int8_linear(x_e, self.gate_up_q[eidx], self.gate_up_s[eidx])
            gate, up = gu.chunk(2, dim=-1)
            h_e = self.act_fn(gate) * up
            out_e = int8_linear(h_e, self.down_q[eidx], self.down_s[eidx])
            out_chunks.append(out_e * sorted_weights[offset:end].unsqueeze(-1))
            offset = end

        if not out_chunks:
            return torch.zeros_like(hidden_states)
        sorted_out = torch.cat(out_chunks, dim=0)
        return torch.zeros_like(hidden_states).index_add(0, sorted_token_idx[:offset], sorted_out)


class Int8Embedding(nn.Module):
    """Frozen per-row INT8 embedding table for the 10M-row PLE n-gram lookup (41 GB -> 20.6 GB)."""

    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("weight", torch.empty(num_embeddings, embedding_dim, dtype=torch.int8, device=device))
        self.register_buffer("scale", torch.empty(num_embeddings, 1, dtype=torch.bfloat16, device=device))

    @torch.no_grad()
    def load_shard(self, row_offset: int, w_bf16: torch.Tensor) -> int:
        rows = w_bf16.shape[0]
        w_f = w_bf16.to(device=self.weight.device, dtype=torch.float32)
        s = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
        q = torch.clamp(torch.round(w_f / s), -127.0, 127.0).to(torch.int8)
        self.weight[row_offset : row_offset + rows].copy_(q)
        self.scale[row_offset : row_offset + rows].copy_(s.to(torch.bfloat16))
        return rows

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        q = F.embedding(indices, self.weight)
        s = F.embedding(indices, self.scale)
        return q.to(torch.bfloat16) * s


def load_qwen4_int8_frozen_bf16_active(
    model_id: str,
    revision: str,
    device: torch.device,
    *, embedding_cls: type[nn.Module] = Int8Embedding,
) -> Any:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(repo_id=model_id, revision=revision, local_files_only=False))
    cfg = AutoConfig.from_pretrained(snap, trust_remote_code=True)
    text_cfg = cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    print(f"Instantiating empty Qwen4MoeForCausalLM (skipping vision & MTP)...", flush=True)
    with init_empty_weights():
        model = Qwen4MoeForCausalLM(text_cfg)

    # Replace frozen experts (66 GB -> 33 GB) and 10M-row PLE n-gram table (41 GB -> 20.6 GB) with INT8 modules
    for i, layer in enumerate(model.model.layers):
        old_exp = layer.mlp.experts
        layer.mlp.experts = Int8Experts(
            old_exp.num_experts,
            old_exp.hidden_dim,
            old_exp.intermediate_dim,
            old_exp.act_fn,
            device=device,
        )

    ple_emb = model.model.layers[1].ple.ple_embedding
    padded_vocab = ple_emb.ngram_embedding.num_embeddings
    emb_dim = ple_emb.ngram_embedding.embedding_dim
    ple_emb.ngram_embedding = embedding_cls(padded_vocab, emb_dim, device=device)

    # Materialize computed buffers on device
    ple_emb.ngram_heads_vocab_sizes = torch.tensor(ple_emb.head_vocab_sizes, dtype=torch.long, device=device)
    ple_emb.ngram_heads_offsets = torch.tensor(ple_emb.head_offsets, dtype=torch.long, device=device)
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)

    # Load all safetensors shards streaming one file at a time
    index_data = json.loads((snap / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index_data["weight_map"]
    shard_to_keys: dict[str, list[str]] = defaultdict(list)
    for k, sf in weight_map.items():
        shard_to_keys[sf].append(k)

    # Determine row offsets for the 128 split n-gram shards by inspecting shapes first (header only, zero RAM)
    ngram_shard_shapes: dict[int, int] = {}
    for sf, keys in shard_to_keys.items():
        ng_keys = [k for k in keys if ".ngram_embedding.shard_" in k]
        if not ng_keys:
            continue
        with safe_open(str(snap / sf), framework="pt", device="cpu") as f:
            for k in ng_keys:
                m = re.search(r"shard_(\d+)\.weight$", k)
                if m:
                    ngram_shard_shapes[int(m.group(1))] = f.get_slice(k).get_shape()[0]
    ngram_offsets: dict[int, int] = {}
    cur_off = 0
    for sid in sorted(ngram_shard_shapes):
        ngram_offsets[sid] = cur_off
        cur_off += ngram_shard_shapes[sid]
    print(f"Mapped {len(ngram_offsets)} n-gram shards ({cur_off} rows / {padded_vocab} padded)", flush=True)

    # Helper to assign parameter/buffer by dotted name on model
    def set_tensor_on_model(name: str, tensor: torch.Tensor) -> None:
        parts = name.split(".")
        obj = model
        for p in parts[:-1]:
            obj = getattr(obj, p)
        leaf = parts[-1]
        if leaf in obj._parameters:
            dt = torch.float32 if tensor.dtype == torch.float32 else torch.bfloat16
            obj._parameters[leaf] = nn.Parameter(tensor.to(device=device, dtype=dt), requires_grad=False)
        elif leaf in obj._buffers:
            obj._buffers[leaf] = tensor.to(device=device)
        else:
            raise KeyError(f"Unexpected key {name}")

    loaded_files = 0
    total_files = len(shard_to_keys)
    for sf in sorted(shard_to_keys):
        with safe_open(str(snap / sf), framework="pt", device="cpu") as f:
            for k in shard_to_keys[sf]:
                if k.startswith("model.visual.") or k.startswith("mtp."):
                    continue
                m_ng = re.search(r"\.ngram_embedding\.shard_(\d+)\.weight$", k)
                if m_ng:
                    sid = int(m_ng.group(1))
                    w = f.get_tensor(k)
                    ple_emb.ngram_embedding.load_shard(ngram_offsets[sid], w)
                    del w
                    continue
                m_ex = re.match(r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", k)
                if m_ex:
                    lidx = int(m_ex.group(1))
                    kind = m_ex.group(2)
                    w = f.get_tensor(k).to(device=device, dtype=torch.bfloat16)
                    model.model.layers[lidx].mlp.experts.load_bf16_weight(kind, w)
                    del w
                    continue
                if k.startswith("model.language_model."):
                    target_name = "model." + k[len("model.language_model.") :]
                    w = f.get_tensor(k)
                    set_tensor_on_model(target_name, w)
                    del w
                elif k == "lm_head.weight":
                    w = f.get_tensor(k)
                    set_tensor_on_model("lm_head.weight", w)
                    del w
        loaded_files += 1
        if loaded_files % 5 == 0 or loaded_files == total_files:
            torch.cuda.empty_cache()
            print(
                f"  loaded shard {loaded_files}/{total_files} | gpu_mem={torch.cuda.memory_allocated()/1e9:.2f} GB",
                flush=True,
            )

    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"] + [
        n for n, b in model.named_buffers() if b.device.type == "meta"
    ]
    if meta_left:
        raise RuntimeError(f"Meta tensors left uninitialized: {meta_left}")
    print(f"All tensors loaded with 0 meta tensors! Total GPU mem: {torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)
    return model


def get_text_backbone_and_head(model: Any) -> tuple[Any, Any]:
    """Unwrap PEFT + CausalLM cleanly to run backbone without full-sequence lm_head."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.get_output_embeddings()
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model, lm_head
    if hasattr(base, "language_model") and hasattr(base.language_model, "model"):
        return base.language_model.model, lm_head
    if hasattr(base, "model"):
        return base.model, lm_head
    raise RuntimeError(f"Unsupported model structure: {type(base)}")


def forward_decision_loss(
    backbone: Any,
    lm_head: Any,
    batch: list[dict[str, Any]],
    pad_id: int,
    eos_id: int,
    device: torch.device,
    brier_weight: float,
    valid_ce_weight: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz = len(batch)
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)

    for i, x in enumerate(batch):
        L = len(x["input_ids"])
        input_ids[i, :L] = torch.tensor(x["input_ids"], dtype=torch.long, device=device)
        attn_mask[i, :L] = 1

    out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
    hidden = out.last_hidden_state  # [B, S, H]

    ans_positions = torch.tensor([x["ans_pos"] for x in batch], dtype=torch.long, device=device)
    eos_positions = torch.tensor([x["eos_pos"] for x in batch], dtype=torch.long, device=device)
    row_idx = torch.arange(bsz, device=device)

    h_ans = hidden[row_idx, ans_positions]  # [B, H]
    h_eos = hidden[row_idx, eos_positions]  # [B, H]

    # Compute 248k-vocab logits ONLY on the 2 supervised tokens per example!
    logits_ans = lm_head(h_ans).float()  # [B, V]
    logits_eos = lm_head(h_eos).float()  # [B, V]

    ans_targets = torch.tensor([x["ans_id"] for x in batch], dtype=torch.long, device=device)
    eos_targets = torch.full((bsz,), eos_id, dtype=torch.long, device=device)

    loss_ce_ans = F.cross_entropy(logits_ans, ans_targets)
    loss_ce_eos = F.cross_entropy(logits_eos, eos_targets)

    brier_terms = []
    valid_ce_terms = []
    correct_valid = 0
    for i, x in enumerate(batch):
        v_ids = torch.tensor(x["valid_ids"], dtype=torch.long, device=device)
        v_logits = logits_ans[i, v_ids]
        v_probs = F.softmax(v_logits, dim=-1)
        gold_idx = x["gold_valid_idx"]
        one_hot = torch.zeros_like(v_probs)
        one_hot[gold_idx] = 1.0
        brier_terms.append(torch.sum((v_probs - one_hot) ** 2))
        valid_ce_terms.append(F.cross_entropy(v_logits.unsqueeze(0), torch.tensor([gold_idx], device=device)))
        if int(torch.argmax(v_probs).item()) == gold_idx:
            correct_valid += 1

    loss_brier = torch.stack(brier_terms).mean()
    loss_valid_ce = torch.stack(valid_ce_terms).mean()

    total_loss = loss_ce_ans + 0.5 * loss_ce_eos + valid_ce_weight * loss_valid_ce + brier_weight * loss_brier
    stats = {
        "loss": float(total_loss.detach().item()),
        "ce_ans": float(loss_ce_ans.detach().item()),
        "ce_eos": float(loss_ce_eos.detach().item()),
        "brier": float(loss_brier.detach().item()),
        "acc": correct_valid / bsz,
    }
    return total_loss, stats


def eval_calibration_metrics(
    score_rows: list[dict[str, float]],
    labels: list[str],
    temperature: float = 1.0,
    n_bins: int = 10,
) -> dict[str, Any]:
    nll = brier = 0.0
    correct = 0
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]
    t = max(temperature, 1e-4)
    confs_correct = []

    for row, y in zip(score_rows, labels):
        mx = max(row.values())
        exps = {k: math.exp((v - mx) / t) for k, v in row.items()}
        s = sum(exps.values())
        p = {k: exps[k] / s for k in row}
        py = max(p.get(y, 1e-12), 1e-12)
        nll -= math.log(py)
        brier += sum((p[k] - (1.0 if k == y else 0.0)) ** 2 for k in p)
        pred = max(p, key=p.get)
        conf = p[pred]
        ok = 1.0 if pred == y else 0.0
        correct += int(ok)
        confs_correct.append((conf, ok))
        bi = min(n_bins - 1, int(conf * n_bins))
        bins[bi][0] += 1
        bins[bi][1] += conf
        bins[bi][2] += ok

    n = len(labels)
    ece = sum((c / n) * abs((a / c) - (cf / c)) for c, cf, a in bins if c > 0) if n else 0.0
    curve = []
    for th in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
        acc_items = [ok for cf, ok in confs_correct if cf >= th]
        cov = len(acc_items) / n if n else 0.0
        acc_at = sum(acc_items) / len(acc_items) if acc_items else 0.0
        curve.append({"min_confidence": th, "coverage": round(cov, 4), "accuracy_accepted": round(acc_at, 4)})
    return {
        "temperature": round(t, 4),
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "nll": round(nll / n, 4) if n else 0.0,
        "brier": round(brier / n, 4) if n else 0.0,
        "ece": round(ece, 4),
        "selective_accuracy_curve": curve,
    }


def fit_temperature(score_rows: list[dict[str, float]], labels: list[str]) -> float:
    best_t = 1.0
    best_nll = 1e18
    for step in range(25, 351, 5):
        t = step / 100.0
        m = eval_calibration_metrics(score_rows, labels, temperature=t)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t
    # Refine around best_t in 0.01 increments
    lo = max(0.15, best_t - 0.06)
    hi = best_t + 0.06
    t = lo
    while t <= hi + 1e-9:
        m = eval_calibration_metrics(score_rows, labels, temperature=t)
        if m["nll"] < best_nll:
            best_nll = m["nll"]
            best_t = t
        t += 0.01
    return round(best_t, 4)


def family_for_type(qt: str) -> str:
    if qt == "bool":
        return "bool"
    if qt == "bool_abstain":
        return "bool_abstain"
    return "mc"


def eval_per_family_metrics(
    score_rows: list[dict[str, float]],
    labels: list[str],
    types: list[str],
    temps: dict[str, float],
    n_bins: int = 10,
) -> dict[str, Any]:
    nll = brier = 0.0
    correct = 0
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]
    confs_correct = []

    for row, y, qt in zip(score_rows, labels, types):
        t = max(temps.get(family_for_type(qt), temps.get("global", 1.0)), 1e-4)
        mx = max(row.values())
        exps = {k: math.exp((v - mx) / t) for k, v in row.items()}
        s = sum(exps.values())
        p = {k: exps[k] / s for k in row}
        py = max(p.get(y, 1e-12), 1e-12)
        nll -= math.log(py)
        brier += sum((p[k] - (1.0 if k == y else 0.0)) ** 2 for k in p)
        pred = max(p, key=p.get)
        conf = p[pred]
        ok = 1.0 if pred == y else 0.0
        correct += int(ok)
        confs_correct.append((conf, ok))
        bi = min(n_bins - 1, int(conf * n_bins))
        bins[bi][0] += 1
        bins[bi][1] += conf
        bins[bi][2] += ok

    n = len(labels)
    ece = sum((c / n) * abs((a / c) - (cf / c)) for c, cf, a in bins if c > 0) if n else 0.0
    curve = []
    for th in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
        acc_items = [ok for cf, ok in confs_correct if cf >= th]
        cov = len(acc_items) / n if n else 0.0
        acc_at = sum(acc_items) / len(acc_items) if acc_items else 0.0
        curve.append({"min_confidence": th, "coverage": round(cov, 4), "accuracy_accepted": round(acc_at, 4)})
    return {
        "temperatures": temps,
        "n": n,
        "accuracy": round(correct / n, 4) if n else 0.0,
        "nll": round(nll / n, 4) if n else 0.0,
        "brier": round(brier / n, 4) if n else 0.0,
        "ece": round(ece, 4),
        "selective_accuracy_curve": curve,
    }


@torch.no_grad()
def evaluate_dataset(
    backbone: Any,
    lm_head: Any,
    tok: Any,
    eos_id: int,
    eval_path: Path,
    device: torch.device,
    eval_batch_size: int = 16,
    cal_temps: dict[str, float] | None = None,
    save_raw_scores: bool = False,
) -> tuple[dict[str, Any], list[dict[str, float]], list[str], list[str]]:
    rows = json.loads(eval_path.read_text())
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    tok_cache: dict[str, int] = {}

    def tid(s: str) -> int:
        if s not in tok_cache:
            tok_cache[s] = single_token_id(tok, s)
        return tok_cache[s]

    def valid_for(r: dict[str, Any]) -> list[str]:
        qt = r["type"]
        lang = r.get("lang", "en")
        if qt == "bool":
            return ["YES", "NO"] if lang == "en" else ["SI", "NO"]
        if qt == "bool_abstain":
            return ["YES", "NO", "?"] if lang == "en" else ["SI", "NO", "?"]
        if r.get("criteria"):
            return list(r["criteria"].keys())
        return infer_valid_tokens(r["prompt"], r["expected"])

    # Pre-tokenize and sort by length to eliminate padding waste during eval
    prepped = []
    for idx, r in enumerate(rows):
        lang = r.get("lang", "en")
        msgs = [
            {"role": "system", "content": SYS_EN if lang == "en" else SYS_ES},
            {"role": "user", "content": r["prompt"]},
        ]
        seq = tok.encode(render_qwen4_prefix(msgs), add_special_tokens=False)
        prepped.append((idx, r, seq))
    prepped.sort(key=lambda x: len(x[2]))

    t0 = time.perf_counter()
    results_by_idx: dict[int, tuple[dict[str, float], bool]] = {}

    for start in range(0, len(prepped), eval_batch_size):
        chunk = prepped[start : start + eval_batch_size]
        bsz = len(chunk)
        max_len = max(len(x[2]) for x in chunk)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        last_pos = []
        for i, (_, _, s) in enumerate(chunk):
            input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
            attn_mask[i, : len(s)] = 1
            last_pos.append(len(s) - 1)

        out = backbone(input_ids=input_ids, attention_mask=attn_mask, use_cache=False, return_dict=True)
        h_last = out.last_hidden_state[torch.arange(bsz, device=device), torch.tensor(last_pos, device=device)]
        logits = lm_head(h_last).float()
        log_probs = F.log_softmax(logits, dim=-1)
        top1_ids = torch.argmax(logits, dim=-1).tolist()

        for i, (orig_idx, r, _) in enumerate(chunk):
            valid = valid_for(r)
            v_ids = [tid(v) for v in valid]
            is_1tok = top1_ids[i] in v_ids
            sc = {v: round(float(log_probs[i, vid].item()), 6) for v, vid in zip(valid, v_ids)}
            results_by_idx[orig_idx] = (sc, is_1tok)

    wall = time.perf_counter() - t0
    score_rows: list[dict[str, float]] = []
    labels: list[str] = []
    types: list[str] = []
    by_task_scores: dict[str, list[tuple[dict[str, float], str]]] = defaultdict(list)
    exact_1tok_ok = 0

    for idx, r in enumerate(rows):
        sc, is_1tok = results_by_idx[idx]
        if is_1tok:
            exact_1tok_ok += 1
        score_rows.append(sc)
        labels.append(r["expected"])
        types.append(r["type"])
        by_task_scores[r["task"]].append((sc, r["expected"]))

    overall_t1 = eval_calibration_metrics(score_rows, labels, temperature=1.0)
    by_task = {}
    for task, items in sorted(by_task_scores.items()):
        tm = eval_calibration_metrics([x[0] for x in items], [x[1] for x in items], temperature=1.0)
        by_task[task] = {
            "n": tm["n"],
            "accuracy": tm["accuracy"],
            "ece": tm["ece"],
            "brier": tm["brier"],
            "nll": tm["nll"],
        }
    report: dict[str, Any] = {
        "dataset": eval_path.name,
        "wall_seconds": round(wall, 2),
        "decisions_per_sec": round(len(rows) / wall, 2) if wall > 0 else 0.0,
        "exact_1tok_rate": round(exact_1tok_ok / len(rows), 4),
        "overall_T1": overall_t1,
        "by_task": by_task,
    }
    if cal_temps:
        report["overall_calibrated_global"] = eval_calibration_metrics(
            score_rows, labels, temperature=cal_temps.get("global", 1.0)
        )
        report["overall_calibrated_per_family"] = eval_per_family_metrics(score_rows, labels, types, cal_temps)
    if save_raw_scores:
        report["raw_scores"] = [
            {"idx": idx, "task": r["task"], "type": r["type"], "expected": r["expected"], "scores": sc}
            for idx, (r, sc) in enumerate(zip(rows, score_rows))
        ]
    return report, score_rows, labels, types


def build_length_bucketed_opt_groups(
    examples: list[dict[str, Any]],
    target_batch_size: int,
    max_micro_batch: int,
    max_tokens_per_mb: int,
    rng: random.Random,
) -> list[list[list[dict[str, Any]]]]:
    """Pack length-sorted examples into dynamic token-budget micro-batches, then shuffle and group into opt steps."""
    # Sort by length with random tie-break
    decorated = [(len(x["input_ids"]), rng.random(), x) for x in examples]
    decorated.sort(key=lambda t: (t[0], t[1]))
    sorted_ex = [t[2] for t in decorated]

    micro_batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_max = 0
    for x in sorted_ex:
        L = len(x["input_ids"])
        next_max = max(cur_max, L)
        if cur and (len(cur) >= max_micro_batch or next_max * (len(cur) + 1) > max_tokens_per_mb):
            micro_batches.append(cur)
            cur = [x]
            cur_max = L
        else:
            cur.append(x)
            cur_max = next_max
    if cur:
        micro_batches.append(cur)

    rng.shuffle(micro_batches)

    opt_groups: list[list[list[dict[str, Any]]]] = []
    g: list[list[dict[str, Any]]] = []
    g_cnt = 0
    for mb in micro_batches:
        g.append(mb)
        g_cnt += len(mb)
        if g_cnt >= target_batch_size:
            opt_groups.append(g)
            g = []
            g_cnt = 0
    if g:
        opt_groups.append(g)
    return opt_groups


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--revision", default="c93e56b88723044caa5fb44d752795e41f7a0cc8")
    p.add_argument("--train-jsonl", required=True)
    p.add_argument("--val-jsonl", required=True)
    p.add_argument("--ood-json", required=True)
    p.add_argument("--cal-json", default="")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--target-batch", type=int, default=16)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--brier-weight", type=float, default=1.0)
    p.add_argument("--valid-ce-weight", type=float, default=0.5)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--save-every", type=int, default=150)
    p.add_argument("--max-opt-steps", type=int, default=0)
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading tokenizer {args.model}@{args.revision}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    eos_id = single_token_id(tok, "<|im_end|>")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    print(f"Tokenizer loaded | eos_id={eos_id} pad_id={pad_id}", flush=True)

    train_ex = prepare_examples(Path(args.train_jsonl), tok, eos_id, args.max_seq_len)
    val_ex = prepare_examples(Path(args.val_jsonl), tok, eos_id, args.max_seq_len)

    print(f"Loading model {args.model} on {device}...", flush=True)
    t_load = time.perf_counter()
    cfg = AutoConfig.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    if Qwen4MoeForCausalLM is not None and getattr(cfg, "model_type", "") == "qwen4_moe":
        model = load_qwen4_int8_frozen_bf16_active(args.model, args.revision, device)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=args.revision,
            dtype=torch.bfloat16,
            device_map={"": 0},
            attn_implementation="sdpa",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        )
    print(f"Model ready in {time.perf_counter() - t_load:.1f}s | mem={torch.cuda.memory_allocated()/1e9:.2f} GB", flush=True)

    # Quick forward-pass sanity check before touching weights
    with torch.no_grad():
        model.eval()
        bb0, hd0 = get_text_backbone_and_head(model)
        test_prompt = render_qwen4_prefix([
            {"role": "system", "content": SYS_EN},
            {"role": "user", "content": "Question: Is 2 + 2 equal to 4?\nOptions: YES, NO"},
        ])
        t_ids = torch.tensor([tok.encode(test_prompt, add_special_tokens=False)], dtype=torch.long, device=device)
        t_out = bb0(input_ids=t_ids, use_cache=False, return_dict=True)
        t_logits = hd0(t_out.last_hidden_state[:, -1, :]).float()[0]
        yes_id = single_token_id(tok, "YES")
        no_id = single_token_id(tok, "NO")
        top_tok = tok.decode([int(torch.argmax(t_logits).item())])
        probs_yn = F.softmax(torch.tensor([t_logits[yes_id], t_logits[no_id]]), dim=0).tolist()
        print(f"Sanity check (2+2=4): top1={top_tok!r} P(YES)={probs_yn[0]:.4f} P(NO)={probs_yn[1]:.4f}", flush=True)

    if args.eval_only:
        model.eval()
        backbone, lm_head = get_text_backbone_and_head(model)
        ood_res, _, _, _ = evaluate_dataset(backbone, lm_head, tok, eos_id, Path(args.ood_json), device, save_raw_scores=True)
        (out_dir / "ood_base_report.json").write_text(json.dumps(ood_res, indent=2) + "\n")
        print("BASE OOD:", json.dumps({k: v for k, v in ood_res.items() if k != "raw_scores"}, indent=2), flush=True)
        return

    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    targets = find_lora_targets(model)
    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=args.rank,
        lora_dropout=0.05,
        bias="none",
        target_modules=targets,
        exclude_modules=r".*(visual|vision|mtp|experts).*",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    backbone, lm_head = get_text_backbone_and_head(model)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)

    epoch_groups = [
        build_length_bucketed_opt_groups(
            train_ex, args.target_batch, args.micro_batch, args.max_tokens, random.Random(args.seed + ep)
        )
        for ep in range(args.epochs)
    ]
    total_opt_steps = sum(len(g) for g in epoch_groups)
    if args.max_opt_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_opt_steps)
    warmup_steps = max(10, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    total_mbs = sum(len(g) for groups in epoch_groups for g in groups)
    print(
        f"Starting training: {len(train_ex)} examples, epochs={args.epochs}, "
        f"target_batch={args.target_batch}, max_mb={args.micro_batch}, max_tokens={args.max_tokens}, "
        f"grad_ckpt={args.grad_ckpt}, total_opt_steps={total_opt_steps}, total_micro_batches={total_mbs}",
        flush=True,
    )

    opt_step = 0
    seen_examples = 0
    best_val_brier = 1e9
    history = []
    t_train = time.perf_counter()

    model.train()
    optimizer.zero_grad(set_to_none=True)

    for epoch, groups in enumerate(epoch_groups):
        for group in groups:
            group_ex = sum(len(mb) for mb in group)
            accum_loss = accum_ce = accum_eos = accum_brier = accum_acc = 0.0

            for mb in group:
                w = len(mb) / group_ex
                loss, st = forward_decision_loss(
                    backbone,
                    lm_head,
                    mb,
                    pad_id,
                    eos_id,
                    device,
                    args.brier_weight,
                    args.valid_ce_weight,
                )
                (loss * w).backward()
                accum_loss += st["loss"] * w
                accum_ce += st["ce_ans"] * w
                accum_eos += st["ce_eos"] * w
                accum_brier += st["brier"] * w
                accum_acc += st["acc"] * w

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
            seen_examples += group_ex

            if opt_step <= 5 or opt_step % 20 == 0 or opt_step == total_opt_steps:
                dt = time.perf_counter() - t_train
                ex_per_s = seen_examples / max(dt, 1e-3)
                eta_m = ((total_opt_steps - opt_step) / (opt_step / max(dt, 1e-3))) / 60.0
                peak_gb = torch.cuda.max_memory_allocated() / 1e9
                print(
                    f"step {opt_step}/{total_opt_steps} | loss={accum_loss:.4f} ce={accum_ce:.4f} "
                    f"eos={accum_eos:.4f} brier={accum_brier:.4f} acc={accum_acc:.3f} | "
                    f"lr={scheduler.get_last_lr()[0]:.2e} | {ex_per_s:.2f} ex/s | eta={eta_m:.1f}m | peak={peak_gb:.1f}GB",
                    flush=True,
                )
                history.append(
                    {
                        "step": opt_step,
                        "loss": round(accum_loss, 4),
                        "ce_ans": round(accum_ce, 4),
                        "ce_eos": round(accum_eos, 4),
                        "brier": round(accum_brier, 4),
                        "acc": round(accum_acc, 4),
                        "elapsed_s": round(dt, 1),
                    }
                )

            if opt_step % args.save_every == 0 or opt_step == total_opt_steps:
                model.eval()
                with torch.no_grad():
                    _, vst = forward_decision_loss(
                        backbone, lm_head, val_ex, pad_id, eos_id, device, args.brier_weight, args.valid_ce_weight
                    )
                print(
                    f"  [VAL step {opt_step}] loss={vst['loss']:.4f} ce={vst['ce_ans']:.4f} "
                    f"eos={vst['ce_eos']:.4f} brier={vst['brier']:.4f} acc={vst['acc']:.3f}",
                    flush=True,
                )
                ckpt_dir = out_dir / f"checkpoint-{opt_step}"
                model.save_pretrained(ckpt_dir)
                if vst["brier"] < best_val_brier:
                    best_val_brier = vst["brier"]
                    model.save_pretrained(out_dir / "best_adapter")
                model.train()

            if opt_step >= total_opt_steps:
                break
        if opt_step >= total_opt_steps:
            break

    model.save_pretrained(out_dir / "final_adapter")
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2) + "\n")

    model.eval()
    cal_temps: dict[str, float] | None = None
    if args.cal_json and Path(args.cal_json).exists():
        print(f"\nFitting held-out calibration temperatures on {args.cal_json}...", flush=True)
        cal_rep, cal_scores, cal_labels, cal_types = evaluate_dataset(
            backbone, lm_head, tok, eos_id, Path(args.cal_json), device
        )
        cal_temps = {"global": fit_temperature(cal_scores, cal_labels)}
        for fam in ("bool", "bool_abstain", "mc"):
            f_sc = [s for s, qt in zip(cal_scores, cal_types) if family_for_type(qt) == fam]
            f_lb = [y for y, qt in zip(cal_labels, cal_types) if family_for_type(qt) == fam]
            if f_sc:
                cal_temps[fam] = fit_temperature(f_sc, f_lb)
        cal_rep["fitted_temperatures"] = cal_temps
        (out_dir / "cal_eval_report.json").write_text(json.dumps(cal_rep, indent=2) + "\n")
        (out_dir / "calibration_qwen4_v5.json").write_text(json.dumps(cal_temps, indent=2) + "\n")
        print(f"Fitted calibration temperatures: {cal_temps}", flush=True)

    print("\nRunning full 811-query OOD evaluation on trained adapter...", flush=True)
    ood_res, _, _, _ = evaluate_dataset(
        backbone, lm_head, tok, eos_id, Path(args.ood_json), device, cal_temps=cal_temps, save_raw_scores=True
    )
    (out_dir / "ood_trained_report.json").write_text(json.dumps(ood_res, indent=2) + "\n")
    print(
        "TRAINED OOD REPORT:\n" + json.dumps({k: v for k, v in ood_res.items() if k != "raw_scores"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
