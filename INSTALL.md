# Running Juan

The Docker build installs a checksum-pinned Blood compiler and builds the binary from the locked package. The final image runs as UID 10001. It includes curl for HTTPS downloads and health checks. Inference and the HTTP API run in one native Blood process.

## Choose a model from Hugging Face

Use the [one-command Docker presets](README.md#pick-your-horse) for Juan Nano, Juanito, Juan y Medio or Mega Juan Turbo. All four models are public. You can download them without a Hugging Face account.

```bash
git clone https://github.com/GodGMN/juan.git
cd juan
```

The installer pins each file to a repository revision in [models.json](setup/models.json). It verifies sizes and Hub checksums before activation. Nano ships as a complete BF16 checkpoint. For Juanito and Juan y Medio, the installer combines BF16 Qwen3 shards with the corresponding rank-32 adapter. Mega uses the two GGUF shards and a separate LoRA and decision head. Setup runs once per cache version under a volume lock. The server mounts the result read-only. Repeating the command uses the cached files.

Use `docker compose -f compose.horse.yaml down` to stop the stack and retain the weights. Include the same GPU overlay used for startup. The stopped setup container may retain the token in Docker metadata until removed. Keep access to the Docker daemon restricted. For another HTTP port prefix the command with `JUAN_PORT=8081`.

## Choosing hardware

[Juan Nano](https://huggingface.co/PolloScript/juan-nano) defaults to CPU with `JUAN_HORSE=nano`. Allow 1.3 GB for its model volume, plus space for Docker images. The preset uses the 0.6B BF16 weights and reports `nano` with uncalibrated scores. CUDA and HIP keep Nano in BF16 by default. Set `JUAN_GPU_WEIGHTS=int8` to reduce GPU memory use. Nano rejects INT4 because it caused low valid token mass even on simple questions. The Q8 GGUF file is unsupported.

Choose one command for Nano on GPU. For AMD, select the render node for your device.

```sh
# NVIDIA Ada
JUAN_HORSE=nano docker compose -f compose.horse.yaml -f compose.cuda.yaml up --build -d

# AMD gfx1151 or gfx1100
JUAN_HORSE=nano JUAN_RENDER_GID=$(stat -c %g /dev/dri/renderD128) JUAN_VIDEO_GID=$(stat -c %g /dev/kfd) \
  docker compose -f compose.horse.yaml -f compose.hip.yaml up --build -d
```

Check `curl -fsS http://127.0.0.1:8080/health` for `"model":"nano"` and either `"backend":"cuda"` or `"backend":"hip"`.

Juanito and Juan y Medio use Qwen3 dense weights and default to CPU. Allow at least 9 GB or 31 GB respectively for the model volume, plus Docker images and enough RAM for weights and working memory. CPU prefill can be slow. For NVIDIA or AMD add `-f compose.cuda.yaml` or `-f compose.hip.yaml` after `-f compose.horse.yaml`. The 14B preset disables the historical FP8 calibration.

Mega Juan Turbo uses Qwen4 MoE and needs a GPU. Its Docker preset targets NVIDIA Ada (SM 89) on Linux with NVIDIA Container Toolkit. It builds kernels from pinned Tintero sources and installs the IQ3_XXS base, n-gram table, final LoRA, mixed head and calibration. Allow 40 GB for weights plus the CUDA build. For AMD, use the [HIP preset](#mega-on-amd).

If you set the optional `HF_TOKEN`, only the setup container receives it. Keep it out of Git and avoid sharing resolved Compose output. To inspect progress, use `docker compose -f compose.horse.yaml logs -f` with the same overrides used for startup.

## Mega on AMD

Use Linux with a compatible AMD driver and Docker Compose 2.30+. From the Juan checkout, run this for Strix Halo (gfx1151). For a Radeon RX 7900 XTX, set `export JUAN_HIP_ARCH=gfx1100` first. Choose the render node for your GPU if it differs.

```bash
JUAN_RENDER_GID=$(stat -c %g /dev/dri/renderD128) JUAN_VIDEO_GID=$(stat -c %g /dev/kfd) \
  docker compose -f compose.horse.yaml -f compose.mega.yaml -f qwen4/compose.hip.yaml up --build -d
```

The last file replaces NVIDIA device access with KFD and DRI. Docker builds the HIP kernels from pinned Tintero sources and caches them. The setup container prepares the same IQ3_XXS weights, LoRA, joint head and calibration as on NVIDIA. No local ROCm compiler or Tintero checkout is needed. The 40 GB estimate covers model files only. Allow additional space for the ROCm image and build cache.

Check `curl -fsS http://127.0.0.1:8080/health` for `"backend":"hip"` and `"joint_head":true`. For manual builds and preexisting weights see [Qwen4 on Strix Halo](#experimental-qwen4-35b-a3b-on-strix-halo).

## Local weights

Place these three files in one directory readable by UID 10001.

- `config.json` for dense Qwen3, with head dimension, RoPE base, RMS epsilon 1e-6 and embedding tying specified.
- `tokenizer.json` from the matching Qwen3 base, with byte-level BPE, array-form merge pairs and ChatML IDs 151644 and 151645.
- `model.safetensors` containing the complete model in BF16 with any adapters already merged. Use a single shard, standard Transformers tensor names and no quantization. A LoRA tarball alone cannot serve requests.

From the checkout, build once and run offline with a read-only mount.

```sh
docker build -t juan:local .
docker run --rm -p 127.0.0.1:8080:8080 \
  -v "$PWD/target/juan-4b:/models:ro" juan:local
```

Keep the mounted files unchanged while Juan is running. Stop the container before replacing them. The 4B model occupies about 8 GB and the OS maps weights on demand. Allow additional RAM for activations, especially with long prompts.

## Alternative for public repositories with merged dense weights

A release image can bake in the public repository and immutable revision without embedding the weights. Build it with `docker build --build-arg JUAN_HF_REPO=owner/repo --build-arg JUAN_HF_REVISION=commit -t juan:release .` using the real ID and hash. Users can then run `docker run --rm -p 127.0.0.1:8080:8080 -v juan-models:/models juan:release`.

Publish the same three files at the root of one public model repository. Once the image and model are available, set `JUAN_IMAGE` to the published image reference, `JUAN_HF_REPO` to the model ID and `JUAN_HF_REVISION` to its commit hash.

```sh
docker run --rm -p 127.0.0.1:8080:8080 \
  -v juan-models:/models -e JUAN_HF_REPO -e JUAN_HF_REVISION "$JUAN_IMAGE"
```

The cache is organized by owner, repository and revision. Downloads use temporary files and rename on success. A cached revision is reused offline. The default revision is `main`, so choose a new revision to update. Use a single writer per cache. For a local mount leave `JUAN_HF_REPO` unset. Missing or incompatible files prevent startup.

## Configuration

- `JUAN_DIR` defaults to `/models` in Docker and `models` outside it.
- `JUAN_MODEL` labels responses. The image defaults to `juan-4b-v4` and loads `config/calibration_4b_v4.json`. Set `JUAN_CALIBRATION` to an empty string for uncalibrated scores or to a matching calibration file. The 14B FP8 evaluation file is specific to that earlier runtime.
- `JUAN_PORT` defaults to 8080. Publish the container port on loopback. The API has no built-in authentication.
- `GET /v1/config` reports limits and temperatures. The complete prompt including instructions and choices must fit 4096 tokens. CPU inference processes questions sequentially. GPU inference groups compatible questions in the same request. CPU prefill can be slow and can delay other requests.
- The model scores the final position over the full vocabulary. Juan normalizes the allowed candidates, applies calibration, and abstains when valid mass or confidence is too low.

For development with Blood 0.0.19 and Clang 19, run `blood check`, `blood test`, then `blood build juan.main -o target/juan`. Start the binary with the same environment variables.

## Prefill and latency

Juan runs the Spanish and English system prompts once before opening the HTTP port. Wait for `/health` before sending traffic. This moves two forward passes to startup. Their per-layer keys and values stay in memory until shutdown.

Within a request Juan compares each tokenized question to its predecessor and reuses the exact common prefix, including the shared context. Group questions by language and keep the context in the top-level field for best reuse. Identical consecutive prompts reuse the vocabulary scores too. Only the two fixed system prefixes survive the request.

The native CPU kernel reads BF16 weight pairs and processes up to 24 positions at a time with FP32 SIMD accumulators. The final layer computes all required keys and values but only the last position needs a query, output projection and MLP. Full-vocabulary scoring preserves the valid-mass check. Floating-point rounding may differ from earlier builds.

To measure a warm decision, send the same request several times after readiness and record `latency_ms`. This includes parsing, tokenization, inference and calibration and excludes HTTP transport. Measure client wall time separately with curl.

```sh
curl -fsS -w '\n%{time_total} s\n' http://127.0.0.1:8080/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"questions":[{"id":"test","type":"bool","question":"¿Madrid está en España?"}]}'
```

## NVIDIA GPU

The optional CUDA library loads Juan Nano, 4B and 14B BF16 checkpoints on Ada GPUs (SM 8.9, including L4 and RTX 4070). The default CPU build has no CUDA dependency. The GPU image needs NVIDIA Container Toolkit on the host.

```sh
JUAN_WEIGHTS=/absolute/path/to/juan-4b \
  docker compose -f compose.yaml -f compose.cuda.yaml up --build
curl -fsS http://127.0.0.1:8080/health
```

Check that `backend` is `cuda` before benchmarking. The Compose override forces CUDA and exits on a missing device or incompatible weights. The GPU image alone defaults to `JUAN_BACKEND=auto`, which falls back to CPU if the library cannot initialize. Set `JUAN_BACKEND=cpu` to skip GPU discovery. Errors during inference are reported to the caller.

For a native build on Linux with the CUDA toolkit and cuBLAS installed, run the following from the project root.

```sh
blood build juan.main -o target/juan
./cuda/build.sh
LD_LIBRARY_PATH="$PWD/target:${LD_LIBRARY_PATH:-}" JUAN_BACKEND=cuda \
  JUAN_DIR=target/juan-4b JUAN_CALIBRATION=config/calibration_4b_v4.json target/juan
```

Blood handles the API, tokenizer, weight layout, layer iteration, prefix selection and decision scoring. The optional CUDA C++ library uses cuBLAS and specialized device kernels. It keeps weights, work buffers and two cached system prefixes and a shared KV workspace in VRAM. Each GPU workspace executes one group at a time. A generation counter prevents reuse of a batch suffix after another request has used the workspace.

## AMD GPU

The HIP image targets AMD gfx1151 and gfx1100 on Linux and uses rocBLAS. The host needs a compatible AMD driver and access to KFD and the render device. Use the render node belonging to the GPU. On a Ryzen AI Max+ 395 with Radeon 8060S, Juan 4B ran with the trained weights. The 14B INT4 and INT8 smoke tests used synthetic weights with the full tensor shapes and a separate output head. They verified memory allocation and a known output. In a separate Blood HIP INT8 run on a Radeon RX 7900 XTX, trained Juan y Medio weights scored 672/811. That run used a GPU-specific build.

```sh
export JUAN_RENDER_GID=$(stat -c %g /dev/dri/renderD128)
export JUAN_VIDEO_GID=$(stat -c %g /dev/kfd)
JUAN_WEIGHTS=/absolute/path/to/juan-4b JUAN_GPU_WEIGHTS=int8 \
  docker compose -f compose.yaml -f compose.hip.yaml up --build
curl -fsS http://127.0.0.1:8080/health
```

Check for `"backend":"hip"`. For 4B and 14B, start with INT8 for short decisions on gfx1151. For 2–96 new tokens the WMMA kernel dequantizes weights in registers while multiplying them. Longer prefills still use rocBLAS with a temporary BF16 matrix. Benchmark BF16 as well if your requests usually exceed this range. Small probability changes are possible near decision thresholds.

Run `python3 scripts/bench_tickets.py` for 1,000 individual ticket classifications and `python3 scripts/bench_groups.py --grouped-only` for 125 requests of eight binary questions. The ticket workload rotates ten messages with distinct IDs. Both use local HTTP after warmup. Compare the same workload across configurations.

Before parallel question batching, the trained 4B model on the Radeon 8060S took 79.73 seconds for individual decisions with INT8 WMMA and 47.77 seconds for grouped decisions. The previous INT8 path took 159.54 and 148.24 seconds. BF16 took 107.92 and 83.59 seconds. Part of the previous individual INT8 benchmark overlapped a Docker build. A separate 100-request control averaged 157.81 ms. These timings measure the two short workloads above.

To check the fused projections against a CPU reference, run the following on gfx1151 with the ROCm development tools installed.

```sh
hipcc -O3 --offload-arch=gfx1151 cuda/test_wmma.hip -o /tmp/test-wmma
/tmp/test-wmma
```

To build the libraries directly with hipcc and rocBLAS development headers installed, run `./cuda/build.sh hip` and use the native launch command above with `JUAN_BACKEND=hip`.

## Juan 14B and GPU weight storage

Supply a merged **BF16** Juan directory with a single `model.safetensors`, `config.json` and `tokenizer.json`. Juan selects the kernel from the model dimensions, including 40 query heads, 8 KV heads, 40 layers and an independent output projection for 14B. Its BF16 checkpoint takes about 29.5 GB on disk. A LoRA adapter on its own or the old FP8 checkpoint cannot be loaded directly.

```sh
JUAN_WEIGHTS=/absolute/path/to/juan-14b JUAN_MODEL=juan-14b-v4 \
  JUAN_GPU_WEIGHTS=int4 JUAN_CALIBRATION='' \
  docker compose -f compose.yaml -f compose.cuda.yaml up --build
```

Use the HIP override and group IDs above for Strix Halo. Both GPU Compose overrides default to `JUAN_GPU_WEIGHTS=auto`, which selects BF16 for Nano and INT8 for 4B and 14B. Set `JUAN_GPU_WEIGHTS` to `int4`, `int8` or `bf16`. The legacy variable `JUAN_CUDA_WEIGHTS` still works on CUDA. Without either variable the native library uses BF16 for Nano and 4B and INT4 for 14B. Quantization runs at startup with a symmetric scale per 128 weights and leaves the checkpoint unchanged. Allow extra device memory for activations, KV storage and the runtime.

CUDA INT8 uses a fused Tensor Core kernel for prefill chunks up to 32 new tokens. Both backends use a quantized matrix-vector kernel for one position and BF16 projections for larger INT4 chunks. INT4 can change decisions and probabilities. Evaluate trained weights before relying on thresholds. Juan discards the default 4B calibration for Nano and 14B. The old FP8 calibration has not been validated on INT4.

## Measuring grouped decisions

Run `python3 scripts/bench_groups.py` on the server host. It alternates eight individual HTTP requests with one request containing eight named questions on the same state. It reports mean time per ticket, threshold crossings and maximum probability change. On CUDA and HIP, Juan packs up to eight consecutive prompts in the same language into one forward pass. It stores their common prefix once. Each branch attends only to that prefix and its own earlier tokens, using its own sequence positions. The GPU starts another group when the packed sequence would exceed 4,096 tokens, including the system prefix. More than ten choices can use several slots. The API counts logical tokens per prompt, including shared prefixes.

With Juan 4B INT8, 125 requests of eight binary questions took 11.09 seconds on the RTX 4070 and 18.89 seconds on the Radeon 8060S. The sequential implementation took 33.44 and 47.77 seconds respectively. The same 96 binary decisions were returned in the separate and grouped runs on each GPU. Confidence may shift near thresholds because kernel selection and accumulation order vary with group size.

Run `python3 scripts/check_parallel.py --port 8080` against a running 4B server to check isolation, concurrent clients, repeated questions, language changes and splitting a 17-question request.

### Continuous batching across clients

The CUDA and HIP servers automatically group ready requests from both POST routes. Juan emits one token per decision, so the scheduler takes new work at each prefill boundary. An idle GPU starts immediately. While it runs, up to 16 HTTP workers prepare the next requests, with at most 64 in flight. The scheduler takes up to eight prompts in arrival order. It splits larger requests into chunks, keeps response channels and logical token counts separate, and retries each request independently if a group fails.

Check `continuous_batching` in `GET /health`. Set `JUAN_CONTINUOUS_BATCHING=0` to disable cross-request scheduling. CPU, GPU libraries without branch support and runtimes with fewer than four task carriers use the synchronous path. Grouping questions in a single request still works on supported GPUs.

Run `python3 scripts/bench_clients.py --clients 16 --requests 1000` on the server host. Each client warms up once, then sends one ticket per HTTP request and waits for its own answer. Repeat with `--clients 1` for isolated latency. Compare the same client count with scheduling enabled and disabled.

### RTX 4070 measurements

With the GPU image's Blood binary and CUDA 12.8 libraries running directly on Linux, the short Madrid request above took 31.2 ms median over loopback HTTP across 30 sequential requests after warmup. The median for a two-question Spanish refund ticket was 80.5 ms per request. The INT8 run used about 5.5 GiB of VRAM. These measurements exclude startup.

On the 811-example out-of-distribution suite, the native CUDA 13.5 build returned 631 correct labels (77.81%). The median HTTP time was 56.9 ms and the 95th percentile was 73.7 ms. The earlier 4B evaluation used a different runtime and hardware. This comparison does not isolate the effect of quantization.

## Experimental Qwen4 35B-A3B on Strix Halo

This opt-in path uses Juan's Blood server, tokenizer and decision scoring with a HIP library built from the Qwen4 sources in [Tintero](https://github.com/GodGMN/tintero/tree/8ca1ad2b4b0f358f2c1824b2ab0926439740c2fc). It packs up to eight compatible prompts, closes the thinking block in the input, disables MTP and reads only the final position. It keeps two system checkpoints and restores recurrent state and KV when switching languages. The 4B calibration is disabled.

Use a ROCm 7.2 development environment with hipBLAS and gfx1151. Place the [ISTA-DASLab IQ3_XXS first shard](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and the matching ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf in one directory. Link the ngram file as Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf. Extract the tokenizer from the same first shard used at runtime.

```sh
export JUAN_DIR=/absolute/path/to/qwen4
export JUAN_QWEN4_GGUF="$JUAN_DIR/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
python3 qwen4/tokenizer.py "$JUAN_QWEN4_GGUF" > "$JUAN_DIR/tokenizer.json"
bash qwen4/build-hip.sh /path/to/tintero
blood build juan.main -o target/juan
export LD_LIBRARY_PATH="$PWD/target/qwen4:/opt/rocm/lib:${LD_LIBRARY_PATH:-}"
export TINTERO_QWEN4_PREFIX=1 TINTERO_QWEN4_ELASTIC=0
export TINTERO_QWEN4_PLE_HOST_MIB=0 TINTERO_QWEN4_PLE_READ_AHEAD=0 TINTERO_QWEN4_PLE_ROW_CACHE=1
target/juan
```

Run `python3 bench/eval_native.py` against each server separately. It compares native `raw` predictions with expected labels (English `YES` maps to `SI`) and reports abstentions and HTTP timing separately. The public base checkpoint is distinct from a trained Juan adapter.

### Juan Qwen4 v5

Use the final PEFT checkpoint from the v5 training run with the two IQ3_XXS shards above. Before launching the server, convert it once with Python 3 and set the adapter path.

```sh
python3 qwen4/adapter.py /path/to/final_adapter "$JUAN_DIR/juan-v5.gguf"
export JUAN_QWEN4_LORA="$JUAN_DIR/juan-v5.gguf"
export TINTERO_QWEN4_PREFILL_CHUNK=640 TINTERO_QWEN4_PREFILL_WINDOW=640
```

For Docker pass `-e JUAN_QWEN4_LORA=/models/juan-v5.gguf` to the run command below. Rebuild both the executable and library. Check that `/health` reports `juan-qwen4-v5` and `qwen4_v5_hf`. Without the adapter the server uses the public base model. The adapter loads before both system prompts are cached. Its temperatures come from the original training evaluation and need validation on IQ3_XXS. Use `JUAN_MOE_BATCH=0` for the serial reference when assessing probability thresholds.

### Optional joint head for v5

Set `JUAN_QWEN4_JOINT` to a native joint checkpoint alongside `JUAN_QWEN4_LORA`.
Docker users can mount the checkpoint with the other weights and pass
`-e JUAN_QWEN4_JOINT=/models/joint.bin`. Confirm that `/health` returns
`joint_head: true` and `continuous_batching: false`. Questions in a group
can influence one another. See the [training and validation guide](scripts/JOINT_HEAD.md).

### Qwen4 Docker image

Build from the Juan root with a local Tintero source checkout at the revision above. The second build uses its source as a named build context. The image contains Juan and the HIP library. It does not need a Tintero server. At startup it extracts the tokenizer from the mounted GGUF. The directory can be read-only.

```sh
docker build --target hip -t juan:hip-q4base .
docker build --build-arg JUAN_HIP_IMAGE=juan:hip-q4base \
  --build-context tintero=/path/to/tintero -t juan:qwen4-hip qwen4
docker run --rm --device /dev/kfd --device /dev/dri \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g /dev/dri/renderD128)" \
  -p 127.0.0.1:8080:8080 -v "$JUAN_DIR:/models:ro" juan:qwen4-hip
```

Check the loaded model with `curl -fsS localhost:8080/health` and run `python3 scripts/check_qwen4.py` for repeated bilingual decisions across clients.

On Atlas (Radeon 8060S), sequential HTTP evaluation over 811 examples yielded 654 correct raw labels for base Qwen4 IQ3_XXS and 631 for Juan 4B INT8. Median latency was 373 ms and 108 ms respectively. The 35B reported 41 abstentions and the 4B reported 14. Some examples expect abstention. The runs used different model families and training, so this does not isolate the effect of quantization. A Docker build overlapped part of the evaluation.

### Qwen4 on the RTX 4070

The experimental native CUDA path uses the same Qwen4 GGUF pair and tokenizer as the HIP build. With CUDA 13.5, an SM89 GPU, and Tintero revision `8ca1ad2b4b0f358f2c1824b2ab0926439740c2fc`, run from the Juan root after preparing `JUAN_DIR`, `JUAN_QWEN4_GGUF` and the tokenizer as above.

```sh
export PATH="/opt/cuda/bin:$PATH"
bash qwen4/build-cuda.sh /path/to/tintero
blood build juan.main -o target/juan
export LD_LIBRARY_PATH="$PWD/target/qwen4-cuda:/opt/cuda/lib64:${LD_LIBRARY_PATH:-}"
. ./qwen4/rtx4070.sh
target/juan
```

The profile targets a 12 GiB card with 32 GiB system memory. The expert pool uses roughly 11.3 GiB of pinned host RAM. The GPU caches a subset of expert weights and the n-gram table stays on disk. Set `TINTERO_QWEN4_VRAM_CAP_MIB` and `TINTERO_QWEN4_HOST_CACHE_MIB` before sourcing the profile to adjust these budgets. The regular 4B CUDA image does not include this optional library.

Set `JUAN_QWEN4_SHARE=1` to opt in to context reuse. The Qwen4 context cache saves one extra checkpoint after a context of at least 16 tokens, before the question. Reuse requires identical context token IDs and language. This can apply across consecutive HTTP requests. Any mismatch replaces the checkpoint. On CUDA and HIP, questions with the same checkpoint can also share the MoE pass. Use `python3 scripts/bench_groups.py --tickets 12` to compare grouped and separate requests. For an independent-ticket control use `python3 scripts/bench_clients.py --clients 1 --requests 24`.

On Theseus, the mean time per ticket with eight questions fell from 1,779 ms to 1,020 ms over 12 tickets after warmup. With sharing enabled, a separate check returned identical probabilities for all 32 questions sent individually or grouped. Comparing sharing on versus off changed 3 of 96 binary decisions. With 24 independent tickets, median latency rose from 231 to 285 ms. Splitting prefill can affect numerical results. Keep reuse off for independent requests and validate the fine-tuned model before enabling it.

### Parallel Qwen4 MoE on CUDA and HIP

Each build requires `patch`. It applies `qwen4/parallel.patch` to a temporary copy of the pinned Tintero sources. Rebuild both the shared library and the Blood executable. Older libraries still serve requests sequentially.

Juan accepts up to eight ready questions in one group. Every branch starts at its own position after the common checkpoint and restores the layer's mutable state before attention. The MoE router sees the packed rows together. Tintero stages missing experts from pinned RAM once per layer for the group. Only the final row of each question goes through the output head. The 4070 profile allows up to 640 packed tokens per pass. Longer inputs use smaller groups or a normal single prefill. Rows below 32 tokens keep the short IQ3 projection path.

- `JUAN_MOE_BATCH=0` disables both forms of Qwen4 batching for a serial control.
- `JUAN_CONTINUOUS_BATCHING=0` disables grouping between HTTP clients while retaining grouping within a request.
- `JUAN_QWEN4_TRACE=1` logs the number of decisions, packed suffix tokens and expert bytes uploaded per pass. Uploads include expert transfers for retries. The counter excludes embeddings, activations and other PCIe traffic.
- Run `python3 scripts/check_moe.py` and `python3 scripts/check_qwen4.py` against a running Qwen4 server to verify isolation, ordering, logical token counts and switching languages.

Quantized kernels can change probabilities with batch shape. Juan repeats an individual prefill if the winning token has less than 80% of the probability mass of the allowed answers or the total allowed mass is below 10%. These are internal retry heuristics. The API's configured confidence and abstention policies still apply.

On Theseus (RTX 4070, CUDA 13.5, base IQ3_XXS), 12 warmed eight-question tickets averaged 1,887 ms with batching off and 790 ms with it on. Expert uploads averaged 14.17 and 2.70 GiB per ticket respectively. All 96 binary labels matched at the 0.5 threshold. The largest absolute probability difference was 0.238. Across 48 independent tickets, both runs returned 47 matching labels and one low-mass rejection. Validate calibrated thresholds on the trained checkpoint before deployment.

To repeat the longer run, start the 4070 profile with context sharing off and run `python3 scripts/bench_groups.py --grouped-only --output grouped.jsonl`. The 125 measured requests took 98.34 seconds for 1,000 decisions on the base model. The script excludes one warmup ticket.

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

CUDA and HIP automatically process up to eight compatible questions together per request. Send multiple questions with the same context to use [parallel inference](#measuring-grouped-decisions).

## Benchmark details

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
