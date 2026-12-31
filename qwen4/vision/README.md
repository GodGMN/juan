# Images in Mega Juan Turbo and Clef-2

The optional native encoder accepts one PNG or JPEG per SystemOne request.
Juanito and Juan y Medio are text-only. The standard Docker images do not include
the vision library. Use a native build on the host as described below.

## Install

Use the [Clef build prerequisites](../clef/README.md#prepare) including the pinned
Tintero checkout and PyTorch. Start at the repository root. The two upstream
models have identical visual tensors. Either release can supply the encoder.
The following commands fetch only the visual ranges (about 893 MB) and export
a fixed-size LibTorch module (about 1.8 GB).

```bash
python3 -m pip install 'transformers==5.27.1' pillow safetensors
python3 qwen4/vision/fetch.py clef target/visual
export OMP_NUM_THREADS=4
python3 qwen4/vision/export.py target/visual
bash qwen4/vision/build.sh target/visual
python3 qwen4/vision/verify.py target/visual target/visual/libjuan_vision.so
export JUAN_VISION="$PWD/target/visual/vision.pt"
export LD_LIBRARY_PATH="$PWD/target/visual${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

The encoder runs on the CPU in the Juan process. The CUDA language model
receives a 14 by 14 grid of image embeddings and spatial rotary coordinates.
Images are resized with aspect ratio preserved and padded to 448 by 448.
Fine print can be lost. Each image consumes 199 prompt tokens. No URL fetch,
video, or separate inference service is involved.

**Clef-2** — Rebuild both the GPU library and Blood executable using the
[Clef instructions](../clef/README.md#prepare). Keep the environment above
when running its launcher.

**Mega Juan Turbo** — Use the adapter, calibration, joint head and two GGUF
shards from the Mega installation. Set MEGA to the installed model directory.

```bash
bash qwen4/build-cuda.sh "$PWD/../tintero-clef" target/mega
blood build -o target/mega/juan
export JUAN_DIR="$PWD/target/mega"
export JUAN_QWEN4_GGUF="$MEGA/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
export JUAN_QWEN4_LORA="$MEGA/adapter.gguf" JUAN_QWEN4_JOINT="$MEGA/joint.bin"
export JUAN_QWEN4_CALIBRATION="$MEGA/calibration.json"
export TINTERO_QWEN4_PREFIX=1 TINTERO_QWEN4_PLE_HOST_MIB=0 TINTERO_QWEN4_PLE_ROW_CACHE=1
unset JUAN_CLEF_DIR
python3 qwen4/tokenizer.py "$JUAN_QWEN4_GGUF" > "$JUAN_DIR/tokenizer.json"
LD_LIBRARY_PATH="$JUAN_DIR:$LD_LIBRARY_PATH" "$JUAN_DIR/juan"
```

## Ask about a picture

Send base64 or a base64 data URI in the top-level images array. Limit each
dimension to 4096 pixels and keep the JSON body under 1 MiB. Use the named
question schema, including a state even when it is empty.

```python
import base64, json, urllib.request
from pathlib import Path

payload = {
    "state": "Look at the photo.",
    "images": [base64.b64encode(Path("photo.jpg").read_bytes()).decode()],
    "questions": {"outside": {"type": "noul", "instructions": "Is this outdoors?"}},
}
req = urllib.request.Request("http://127.0.0.1:8080/v1/systemone",
                             json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req)))
```

Run `python3 qwen4/vision/smoke.py` against the server on port 8080 to check
red and blue images, repeatability, malformed input, and text after images.
The test checks that pixels change predictions. It does not measure accuracy
on natural photographs or documents.
