# Clef-2 text decisions in Juan

Juan serves Cloudflare Clef-2 in one process. The Blood HTTP layer loads a native
library with the Tintero CUDA prefill, a Rust Qwen4 tokenizer and schema encoder,
and the joint decision head in LibTorch. Python prepares the artifacts and runs
the reference tests. Serving does not launch Python, llama.cpp or another server.

## Prepare

Run these commands from the Juan repository root. Use Linux x86-64, Blood, Rust
with Cargo, a C++20 compiler, patch, curl, OpenSSL, a CUDA toolkit with nvcc and a matching
CUDA PyTorch installation. Keep the PyTorch libraries available at the same path
when serving. The default CUDA architecture is sm_89 for the L4. Set CLEF_ARCH
before building for a different CUDA architecture. Build the Blood executable
on the deployment host or with a compatible glibc. A Debian 12 executable
using DT_RELR needs glibc 2.36 or later, even if the CUDA library builds on
Ubuntu 22.04.

Allow about 40 GB for the model files plus space for the toolchain and build.
The [IQ3_XXS backbone and Q8_0 n-gram table](https://huggingface.co/Xylolabs/clef-2-GSQ-RCO-GGUF/tree/161278ca1a58d109271e2e5c2b909b2ae7c608c5)
are quantizations of the Clef-2 checkpoint. The [official release](https://huggingface.co/Cloudflare/clef-2/tree/0fe0dd34811ce7402715d7f37ea48ae3147394df)
supplies the tokenizer, the decision modules, head weights and original BF16
output embeddings. The downloader checks SHA-256 before publishing each file.
It extracts only the output tensor from shard 32 using an HTTP byte range.

```bash
python3 -m pip install safetensors tiktoken
bash qwen4/clef/fetch.sh target/clef-model
bash qwen4/clef/fetch.sh target/clef-model backbone
python3 qwen4/clef/export.py target/clef-model
git clone --no-checkout https://github.com/GodGMN/tintero.git ../tintero-clef
git -C ../tintero-clef checkout --detach 8ca1ad2b4b0f358f2c1824b2ab0926439740c2fc
bash qwen4/clef/build.sh ../tintero-clef target/clef-build
blood build -o target/clef-build/juan
bash qwen4/clef/run.sh target/clef-model target/clef-build
```

The build patches a temporary copy of Tintero. Use only a trusted local model
directory. The export executes pinned Python code and creates a TorchScript
module. Re-export it with the installed PyTorch version after changing runtimes.

## Use

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model":"clef-2",
  "state":{"message":"The sky is blue."},
  "questions":{
    "color":{"type":"choice","instructions":"What color is the sky?","criteria":{"red":"red","blue":"blue"}},
    "blue":{"type":"noul","instructions":"The sky is blue."},
    "rating":{"type":"score","instructions":"How blue is the sky?","criteria":["not blue","blue"]}
  }
}'
```

Setting JUAN_CLEF_DIR selects this mode at startup. The launcher also specifies
JUAN_QWEN4_GGUF and JUAN_CLEF_NGRAM. Start Juan without these variables to use
the standard backend. Juan v5 adapters, calibration and refusal thresholds do
not participate in Clef inference.

Both POST routes, /v1/systemone and /v1/decide, accept the named SystemOne
schema in this mode. State can be text or JSON. For PNG or JPEG input, [enable the vision encoder](../vision/README.md). Video is unsupported.
Questions in one request share evidence. Separate requests always reset the
backbone and never share joint attention. Responses use the Cloudflare rounding
rules, so rounded probabilities may sum to slightly more or less than one.

Default limits are 4096 tokens including the schema, 32 fields, 255 options per
field and 1 MiB per body. Set JUAN_MAX_CONTEXT_TOKENS (128 to 16384) and
JUAN_MAX_QUESTIONS before startup. The encoder truncates the state to fit the
schema. A schema that exceeds the budget returns HTTP 400.

## Verify

```bash
blood check
blood test
bash qwen4/clef/test.sh
```

The CPU test downloads about 1.24 GB, builds a separate fixture library with a
deterministic prefill and exercises the real Blood server. It compares tokens,
question and option spans, logits and formatted answers with Cloudflare's
implementation. It also checks media rejection and truncation. Never deploy the
fixture library.

For the CUDA comparison stop the server first so the model fits in VRAM.

```bash
source qwen4/clef/env.sh target/clef-model target/clef-build
g++ -std=c++20 -shared -fPIC qwen4/clef/probe.cpp -o target/clef-build/probe.so
python3 qwen4/clef/verify.py target/clef-build/libjuan_clef.so target/clef-build/probe.so
```

The probe supplies the same quantized backbone states to the original FP32
decision head and the exported head. This isolates head error from quantization.
It does not measure divergence from the complete 113.65 GB BF16 backbone.
Run `CLEF_REAL=1 python3 qwen4/clef/smoke.py` against the running server for
a change-of-state and repeatability test.
