<p align="center">
  <img src="assets/juan.png" width="172" alt="Juan">
</p>

<h1 align="center">One token. One decision.</h1>

<p align="center">
  Juan is a Spanish horse. Ask in English or Spanish and he answers <strong>SI</strong> or <strong>NO</strong>.<br>
  He can also pick from a list or say <strong>?</strong> when the evidence is missing.
</p>

<p align="center">
  <a href="#pick-your-horse"><strong>Run locally</strong></a> ·
  <a href="https://huggingface.co/collections/sergiogmn/juan-6b355a460928e785e233bdf4">Models</a> ·
  <a href="INSTALL.md#use-an-existing-typesafe-client">Switch from Jev</a> ·
  <a href="INSTALL.md">Docs</a>
</p>

[![Juanito answers SI with 95.62% confidence](assets/juan-request.gif)](#ask-juan)

[![811 decisions. Clef-2 87.79%, Jev 87.67%, Mega Juan Turbo 85.57%, Juan y Medio 83.11%, Juanito 78.18%.](assets/juan-family-811.png)](INSTALL.md#benchmark-details)

[Benchmark details](INSTALL.md#benchmark-details) · 811 questions reused during development, with different prompts and runtimes.

## Pick your horse

Docker downloads the weights and starts the [Blood engine](src/main.blood) and [decision API](src/api.blood) locally. With Docker Compose 2.30+, [clone Juan](INSTALL.md#choose-a-model-from-hugging-face) and choose one command. No Hugging Face token required.

**[Juan Nano](https://huggingface.co/PolloScript/juan-nano)** · 0.6B · CPU, CUDA or HIP · 1.3 GB disk

```bash
JUAN_HORSE=nano docker compose -f compose.horse.yaml up --build -d
```

**[Juanito](https://huggingface.co/sergiogmn/juan-mini-4b)** · 4B · CPU · 9 GB disk

```bash
docker compose -f compose.horse.yaml up --build -d
```

**[Juan y Medio](https://huggingface.co/sergiogmn/juan-14b)** · 14B · CPU · 31 GB disk

```bash
JUAN_HORSE=medio docker compose -f compose.horse.yaml up --build -d
```

**[Mega Juan Turbo](https://huggingface.co/sergiogmn/juan-mega-turbo-35b-a3b)** · 35B-A3B · NVIDIA Ada or [AMD](INSTALL.md#mega-on-amd) · 40 GB disk

```bash
docker compose -f compose.horse.yaml -f compose.mega.yaml up --build -d
```

[GPU options](INSTALL.md#choosing-hardware) · For Juan Nano, Juanito or Juan y Medio, add `-f compose.cuda.yaml` or `-f compose.hip.yaml` before `up`. For Mega on AMD, add `-f qwen4/compose.hip.yaml` before `up`.

For Cloudflare's model, see [Clef-2 text decisions on CUDA](qwen4/clef/README.md). This optional build serves named SystemOne questions in Juan using Clef-2 weights.

[Enable PNG and JPEG input](qwen4/vision/README.md) for Mega Juan Turbo or Clef-2 with the optional native vision encoder.

## Ask Juan

Once [health](http://127.0.0.1:8080/health) is ready, try the demo.

```bash
curl -fsS http://127.0.0.1:8080/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"lang":"en","context":"Juan is a Spanish horse.","questions":[{"id":"horse","type":"bool","question":"Is Juan a horse?"}]}'
```

Look for `"raw": "SI"` and `"value": true`. [Route a support ticket](INSTALL.md#route-a-support-ticket)
