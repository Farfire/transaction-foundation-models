#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p data

fetch_checked() {
    local file=$1
    local sha=$2
    local url=$3
    if [[ ! -f "$file" ]]; then
        curl -fsSL --retry 3 "$url" -o "$file.part"
        printf '%s  %s\n' "$sha" "$file.part" | shasum -a 256 -c -
        mv "$file.part" "$file"
    fi
    printf '%s  %s\n' "$sha" "$file" | shasum -a 256 -c -
}
fetch_checked data/transactions.tgz e9f589a0958f40d60f81b1a2e8428db86e00c05755caf44fb055827976c0efa2 \
    'https://ibm.ent.box.com/index.php?rm=box_download_shared_file&shared_name=mhrtz6xiknblqznoi9h4f390scoqustt&file_id=f_770766751708'
if [[ "${1:-}" == "--nvidia" ]]; then
fetch_checked data/nvidia.safetensors 71c5899c2ab0146c209207d67efc65dda882f4966ae09877b2580c14bcb62cbe \
    'https://media.githubusercontent.com/media/NVIDIA-AI-Blueprints/transaction-foundation-model/04ffa4d3f216b2b6d21bc875ef3c815cbf6b3547/models/decoder-foundation-model/model-00001-of-00001.safetensors'
fi
if [[ ! -s data/card_transaction.v1.csv ]]; then
    tar -xzf data/transactions.tgz -C data card_transaction.v1.csv
fi
