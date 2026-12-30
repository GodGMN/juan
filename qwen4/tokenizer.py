"""Extract the tokenizer carried by the first Qwen4 GGUF shard."""
import json
import struct
import sys


def scalar(fmt):
    return struct.unpack("<" + fmt, src.read(struct.calcsize("<" + fmt)))[0]


def value(kind):
    if kind == 8:
        return src.read(scalar("Q")).decode()
    if kind == 9:
        item, count = scalar("I"), scalar("Q")
        return [value(item) for _ in range(count)]
    return scalar("BbHhIif?xxQqd"[kind])


with open(sys.argv[1], "rb") as src:
    if src.read(4) != b"GGUF" or scalar("I") != 3:
        raise ValueError("Expected GGUF v3")
    tensors, count = scalar("Q"), scalar("Q")
    fields = {}
    for _ in range(count):
        name = value(8)
        entry = value(scalar("I"))
        if name in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
            fields[name] = entry
        if len(fields) == 2:
            break

vocab = {token: i for i, token in enumerate(fields["tokenizer.ggml.tokens"])}
merges = [pair.split(" ", 1) for pair in fields["tokenizer.ggml.merges"]]
json.dump({"model": {"vocab": vocab, "merges": merges}}, sys.stdout, ensure_ascii=False)
