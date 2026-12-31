"""Parity of native encoding, spans and logits against the pinned Cloudflare release."""

import ast
import ctypes as C
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import tiktoken
import torch
from export import reference
from tiktoken.load import load_tiktoken_bpe

root = Path(os.environ["JUAN_CLEF_DIR"])
ref, source = reference(root)
config = json.loads((root / "tokenizer_config.json").read_text())
pattern = next(
    ast.literal_eval(n.value)
    for n in ast.walk(ast.parse((root / "tokenization_qwen4.py").read_text()))
    if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "pat_str"
)
enc = tiktoken.Encoding(
    name="qwen4",
    pat_str=pattern,
    mergeable_ranks=load_tiktoken_bpe(str(root / "tiktoken.model")),
    special_tokens={
        v["content"]: int(k) for k, v in config["added_tokens_decoder"].items()
    },
)


def tokenizer(s, **kwargs):
    return SimpleNamespace(input_ids=enc.encode(s, allowed_special="all"))


lib = C.CDLL(sys.argv[1], mode=C.RTLD_GLOBAL)
probe = C.CDLL(sys.argv[2]) if len(sys.argv) > 2 else None
assert lib.juan_clef_init(4096, 32) == 0
ptr = C.POINTER
callback = C.CFUNCTYPE(
    C.c_int,
    ptr(C.c_uint32),
    C.c_size_t,
    ptr(C.c_int64),
    C.c_size_t,
    ptr(C.c_int64),
    C.c_size_t,
    ptr(C.c_float),
    C.c_void_p,
    C.c_size_t,
)
lm = torch.from_file(
    str(root / "lm_head.bf16"), size=248320 * 2048, dtype=torch.bfloat16
).view(-1, 2048)
compiled = torch.jit.load(str(root / "clef.pt")).eval()
case = {
    "model": "clef-2",
    "state": {"z": [2, 1], "a": "Café ☕ — 東京\nHola"},
    "questions": {
        "sent": {
            "type": "choice",
            "instructions": "¿Idioma?",
            "criteria": {"z": "inglés", "a": "español", "c": None},
        },
        "ok": {"type": "noul", "criteria": {"true": "Sí"}},
        "n": {"type": "score", "criteria": ["malo", {"name": "bien"}]},
    },
}


@torch.inference_mode()
def check(req):
    r = ref.encode_record(tokenizer, req, max_length=4096)
    body = json.dumps(req).encode()
    buf = C.create_string_buffer(1 << 20)
    captured = []

    @callback
    def capture(ids, n, fields, nf, opts, no, scores, image, size):
        captured.append(
            (
                ids[:n],
                [fields[i : i + 5] for i in range(0, nf * 5, 5)],
                [opts[i : i + 3] for i in range(0, no * 3, 3)],
            )
        )
        return 0

    assert lib.clef_request(body, len(body), buf, len(buf), 4096, 32, capture) > 0
    tokens, fields, opts = captured[0]
    assert tokens == list(r.input_ids), (tokens[:80], r.input_ids[:80])
    expected, choices = [], []
    for i, q in enumerate(r.questions):
        first = len(choices)
        choices.extend([a, b, i] for a, b in q.option_spans)
        expected.append([*q.question_span, q.question_type, first, len(choices)])
    assert fields == expected and opts == choices
    ids = torch.tensor(tokens)
    if probe:
        h = torch.empty(len(tokens), 2048, dtype=torch.float32)
        assert (
            probe.inspect_prefill(
                (C.c_uint32 * len(tokens))(*tokens),
                len(tokens),
                C.c_void_p(h.data_ptr()),
            )
            == 0
        )
        assert torch.isfinite(h).all()
    else:
        h = (
            (torch.arange(ids.numel() * 2048).view(-1, 2048) + ids[:, None]) % 127 - 63
        ).float() / 64
    want = source(h[None], ids[None], torch.ones_like(ids)[None], [r], lm.float())[0]
    device = "cuda" if probe else "cpu"
    got = compiled.to(device)(
        h.to(device), lm[ids].float().to(device), fields, opts
    ).cpu()
    diff = (got - torch.cat(want)).abs().max().item()
    torch.testing.assert_close(got, torch.cat(want), rtol=1e-4, atol=2e-5)
    n = lib.juan_clef(body, len(body), buf, len(buf))
    assert n > 0, n
    result = json.loads(buf.raw[:n])
    for q, scores in zip(r.questions, want):
        a = ref.systemone_answer(
            req["questions"][q.question_id],
            dict(zip(q.option_ids, scores.softmax(0).tolist())),
        )
        actual = result["answers"][q.question_id]
        if probe:
            print("official", a, "native", actual, flush=True)
            if "choice" in a:
                assert actual["choice"] == a["choice"]
            for name in ["score", "confidence", "noul"]:
                if name in a:
                    assert abs(actual[name] - a[name]) < 0.001
            for key, value in a.get("probabilities", {}).items():
                assert abs(actual["probabilities"][key] - value) < 0.001
        else:
            assert actual == a, (result, a)
    print(
        "tokens",
        len(tokens),
        "fields",
        len(fields),
        "max logit error",
        diff,
        flush=True,
    )


check(case)
check(
    dict(case, state="é " * (720 if probe else 5000), questions={"a": {"type": "noul"}})
)
for bad in [
    dict(case, images=["x"]),
    dict(case, questions={}),
    dict(case, questions={"x": {"type": "choice", "criteria": {}}}),
]:
    b = json.dumps(bad).encode()
    assert lib.juan_clef(b, len(b), C.create_string_buffer(10), 10) == -1
