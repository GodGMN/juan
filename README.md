<p align="center">
  <img src="assets/juan.png" width="172" alt="Juan">
</p>

<h1 align="center">One token. One decision.</h1>

<p align="center">
  Juan is a Spanish horse who reads English and Spanish.<br>
  Ask a yes-or-no question and he answers <strong>SI</strong> or <strong>NO</strong>. Give him a list and he picks one.<br>
  Run him locally with Docker and get a typed answer, a confidence score and the option to abstain.
</p>

<p align="center">
  <a href="#pick-your-horse"><strong>Run Juan</strong></a> ·
  <a href="https://huggingface.co/collections/sergiogmn/juan-6b355a460928e785e233bdf4">Model weights</a> ·
  <a href="#use-an-existing-typesafe-client">Switch from Jev</a> ·
  <a href="INSTALL.md">Installation guide</a>
</p>

[![POST /v1/decide with “Juan is a Spanish horse.” and “Is Juan a horse?” returns SI, true and 0.9562 confidence on Juanito.](assets/juan-request.gif)](#ask-juan)

## Benchmarks

**Mega Juan Turbo scored 85.57%** across 811 English and Spanish questions, within 2.1 percentage points of Jev and 2.3 of Clef-2.

![Accuracy across five tasks. Clef-2 87.79%, Jev 87.67%, Mega Juan Turbo 85.57%, Juan y Medio 83.11% and Juanito 78.18%.](assets/juan-family-811.png)

We reused these questions during development. Each system ran with its own prompts and runtime.

<details>
<summary>Full results, hardware and scoring</summary>

| Model | Correct | Accuracy | AG News | BoolQ | XNLI ES | StrategyQA | Business ES |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clef-2 | 712/811 | 87.79% | 91.5% | 92.5% | 84.0% | 79.3% | 93.4% |
| Jev 1.14.0 | 711/811 | 87.67% | 88.0% | 95.0% | 83.5% | 80.0% | 95.1% |
| Mega Juan Turbo | 694/811 | 85.57% | 90.5% | 94.0% | 80.0% | 72.0% | 93.4% |
| Juan y Medio | 674/811 | 83.11% | 89.5% | 87.0% | 81.5% | 71.3% | 83.6% |
| Juanito | 634/811 | 78.18% | 88.0% | 88.0% | 65.0% | 68.0% | 82.0% |

We scored exact labels on [811 English and Spanish questions](bench/eval_ood_811.json), including expected abstentions. See the [per-task counts and dataset checksum](bench/results/juan-family-811.json).

Juanito and Juan y Medio are v4 runs with vLLM on an NVIDIA L4, with FP8 for the 14B. Mega Juan Turbo used the final LoRA, mixed decision head and frozen calibration on Blood with IQ3_XXS and a Radeon RX 7900 XTX. Clef-2 used Q4_K_M with llama.cpp. Jev used the TypeSafe API.

[Juan v4 accuracy and calibration](assets/juan-v4-benchmark.png) · [Juan v4 vs. TypeSafe Jev on out-of-distribution data](assets/juan-v4-vs-jev-ood.png)

</details>

## Pick your horse

Docker packages the [decision harness](src/api.blood), [Jev-compatible text API](src/jev.blood) and [Blood inference engine](src/main.blood) together. Blood keeps both system prompts warm and scores only the allowed answers. Inference runs on your machine, with no hosted API or separate model server.

From this checkout, run **one** of the commands below with Docker Compose v2.30 or newer. While the models are private, export `HF_TOKEN` with read access in your shell first. Only the setup container receives it. Keep the token out of Git and do not share resolved Compose output.

### [Juanito](https://huggingface.co/sergiogmn/juan-mini-4b) · 4B

```bash
docker compose -f compose.horse.yaml up --build -d
```

### [Juan y Medio](https://huggingface.co/sergiogmn/juan-14b) · 14B

```bash
JUAN_HORSE=medio docker compose -f compose.horse.yaml up --build -d
```

Both dense models default to CPU. Allow at least 9 GB or 31 GB respectively for the model volume, plus space for Docker images. CPU prefill can be slow. Allow enough available RAM for the weights plus working memory. Disk paging can stall requests. For NVIDIA or AMD add `-f compose.cuda.yaml` or `-f compose.hip.yaml` after the first filename. See [GPU requirements](INSTALL.md#nvidia-gpu). The 14B GPU path has only been tested with synthetic weights. Its historical FP8 calibration is disabled for BF16.

### [Mega Juan Turbo](https://huggingface.co/sergiogmn/juan-mega-turbo-35b-a3b) · 35B-A3B

```bash
docker compose -f compose.horse.yaml -f compose.mega.yaml up --build -d
```

This experimental preset targets NVIDIA Ada (SM 89) on Linux with NVIDIA Container Toolkit. It builds the Qwen4 kernels from pinned Tintero sources and installs the IQ3_XXS base, n-gram table, final LoRA, mixed head and calibration. Allow 40 GB for weights plus the CUDA build. For Strix Halo see the [HIP build](INSTALL.md#experimental-qwen4-35b-a3b-on-strix-halo).

## Ask Juan

Docker builds the native server. A separate setup container downloads [pinned files](setup/models.json) from Hugging Face, verifies them and prepares the selected horse in a persistent volume. It merges the dense adapters once. Python exits before Blood starts serving. Wait for `curl -fsS http://127.0.0.1:8080/health` to return success. To inspect progress, use `docker compose -f compose.horse.yaml logs -f`.

```bash
curl -fsS http://127.0.0.1:8080/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"lang":"en","context":"Juan is a Spanish horse.","questions":[{"id":"horse","type":"bool","question":"Is Juan a horse?"}]}'
```

Juanito returned `"SI"` in `results.horse.raw`, `true` in `results.horse.value` and `0.9562` in `results.horse.confidence` for the demo above. Scores can vary by model and calibration.

For a Spanish request, set `lang` to `"es"` and try “¿Juan es un caballo?” with “Juan es un caballo español.” For Jev text workloads, [point the existing SDK at Juan](#use-an-existing-typesafe-client). Media and box questions are unsupported. For premerged weights or offline use see [local installation](INSTALL.md#local-weights).

## Route a support ticket

```bash
curl -s http://127.0.0.1:8080/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{
    "lang": "en",
    "context": "I was charged twice. Please refund the second payment.",
    "min_confidence": 0.85,
    "questions": [
      {"id": "refund", "type": "bool", "question": "Does the customer want a refund?"},
      {"id": "team", "type": "choice_abstain", "question": "Which team should handle this?", "choices": ["Support", "Billing", "Sales"]}
    ]
  }'
```

For this ticket, expect `results.refund.raw` to be `"SI"` and the two values to be `true` and `"Billing"`. Each answer includes a confidence score and an `abstained` flag.

For boolean questions, use `value` in your code. It is `true`, `false` or `null` on abstention. The native API uses `SI` and `NO` in both `raw` and the keys of `probs`. A `bool_abstain` question also allows `?`. A confidence threshold can set `value` to `null` while `raw` still shows the winning label.

The `lang` setting selects the prompt. Internally, English prompts score `YES` and Spanish prompts score `SI`. The harness exposes both as `SI` with the original probability. If you previously read `raw == "YES"` or `probs.YES`, switch to `value` or `probs.SI`. The Jev-compatible endpoint is unchanged.

## Use an existing TypeSafe client

CPU requests can exceed the SDK default timeout of 10 seconds. The example allows two minutes. Keep your existing `system_one` calls and set the SDK base URL to Juan's server root, without `/v1`. The SDK requires a key. Use a placeholder because Juan does not authenticate requests. Keep the port private.

```bash
export TYPESAFE_BASE_URL=http://127.0.0.1:8080
export TYPESAFE_API_KEY=local
```

```python
from typesafe_sdk import TypeSafeClient, Noul, Choice

client = TypeSafeClient(timeout=120.0)
result = client.system_one(
    state={"message": "I was charged twice. Please refund the second payment."},
    questions={
        "refund": Noul(instructions="Does the customer want a refund?"),
        "team": Choice(instructions="Which team should handle this?", criteria={
            "billing": "Payments and refunds", "support": "Technical support",
        }),
    },
)
print(result.answers["team"].choice)
```

For direct HTTP calls, use `POST /v1/decide`. It accepts both Juan's native payload above and TypeSafe's `state` with named `questions`. The SDK uses `POST /v1/systemone` for the latter. Both routes accept zstd. `GET /v1/models` lists the loaded model. Aliases starting with `jev-` select that same local model and responses report its actual name.

- `noul` returns the probability of yes. `choice` preserves your keys. `score` returns the probability-weighted mean of your zero-based rubric (1–10 levels). Confidence is the highest option probability.
- A single option is deterministic. For 11–255 choices, Juan estimates probabilities across groups of up to ten using the first option as a shared reference. Each additional group requires another inference. `usage` counts logical prompt tokens including cached prefixes and one output token per inference.
- Juan's local size limits and minimum valid token mass apply. Insufficient mass returns HTTP 422. Media assets and `box` questions return HTTP 400. Text compatibility does not imply identical predictions or calibration.

CUDA and HIP automatically process up to eight compatible questions together per request. Send multiple questions with the same context to use [parallel inference](INSTALL.md#measuring-grouped-decisions).
