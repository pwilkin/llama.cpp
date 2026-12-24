#!/usr/bin/env bash
# Makes the drafter's parameter file from the DFly2.1 tensors of the original checkpoint. usage: prepare.sh CARD_DIR PYTHON (with numpy)
set -euo pipefail
card=$1 python=$2
shard=$card/dfly.safetensors
curl -sfL --retry 3 -o "$shard" https://huggingface.co/tencent/Hy4.1-flash-INT4/resolve/511b3709fccd1889fbc2f5abb8b957fbdbaf1872/model-00132-of-00132.safetensors
echo "321732aa892fa55f9f430e19162be9e6032a452d0952bd061736dc4efa97e48f  $shard" | sha256sum -c
"$python" -I "$card/dfly_gguf.py" "$shard" "$card/parameter/Hy4.1-flash-DFly2.1-Q8_0.gguf"
rm "$shard"
