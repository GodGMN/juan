#!/bin/bash
set -euo pipefail
mkdir -p "$1"
cd "$1"
cf=https://huggingface.co/Cloudflare/clef-2/resolve/0fe0dd34811ce7402715d7f37ea48ae3147394df
gg=https://huggingface.co/Xylolabs/clef-2-GSQ-RCO-GGUF/resolve/161278ca1a58d109271e2e5c2b909b2ae7c608c5
fetch() {
    local file=$1 hash=$2 url=$3
    shift 3
    if [[ -f $file ]] && echo "$hash  $file" | sha256sum --check --status; then return; fi
    curl -fsSL --retry 4 --connect-timeout 20 "$@" "$url" -o "$file.part"
    [[ $(openssl dgst -sha256 -r "$file.part" | cut -d" " -f1) == "$hash" ]] || { echo "Invalid SHA-256 for $file" >&2; exit 1; }
    echo "$file verified"
    mv "$file.part" "$file"
}
if [[ ${2:-} == backbone ]]; then
    fetch clef.gguf 2ae02d63b7d7bc4c80097d6aee72d1260f97bd24a919349d21c877c3b4605abf "$gg/clef-2-GSQ-RCO-IQ3_XXS.gguf" &
    main=$!
    fetch ngram.gguf aac7cb6e9c4ac5465e090d459b899f16cece1e4fd3e5d80c88349ee2eb095669 "$gg/ngram/clef-2-ngram-Q8_0.gguf"
    wait "$main"
    exit
fi
fetch joint_schema_model.py 3f701277df6448ab0dcbd927488e1b87edaf3275ca2353d2a5938a8b9540145e "$cf/joint_schema_model.py"
fetch joint_head_config.json 3502f367ebca9a2d1f670d9bae1fea20e9bfd3b699107ad0906b0324de2c0e1a "$cf/joint_head_config.json"
fetch tokenizer_config.json 530726b89874b5718007a8d85e36a05616c370ce236a90dc5c6fcf7d3d7fb589 "$cf/tokenizer_config.json"
fetch tiktoken.model 0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315 "$cf/tiktoken.model"
fetch tokenization_qwen4.py ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18 "$cf/tokenization_qwen4.py"
fetch joint_head.safetensors c84e7552d1946746ccaa8ecffcaf481225f2708618fc4412b521d13319059b55 "$cf/joint_head.safetensors"
# The first tensor in shard 32 begins after the 59192-byte Safetensors header.
fetch lm_head.bf16 a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3 "$cf/model-00032-of-00033.safetensors" -r 59192-1017177911 --max-filesize 1017118720
