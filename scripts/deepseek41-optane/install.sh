#!/usr/bin/env bash
set -euo pipefail

src=$(dirname "$(realpath "$0")")
bin=$(realpath "${1:-build-optane}/bin")
dest="$HOME/.local/opt/llama-deepseek41"
unit=llama-deepseek41.service
units="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"

if systemctl --user is-active --quiet "$unit"; then
    echo "Stop $unit before updating it." >&2
    exit 1
fi
for file in llama-server libggml-hip.so libggml-cuda.so; do
    test -f "$bin/$file" || { echo "Missing $bin/$file" >&2; exit 1; }
done
install -d "$dest/bin" "$units"
cp -a "$bin/llama-server" "$bin"/lib{ggml*,llama,llama-common,llama-server-impl,mtmd}.so* "$dest/bin/"
install -m 644 "$src"/{experts.txt,serve.py} "$dest/"
install -m 644 "$src/$unit" "$units/"
systemctl --user daemon-reload
echo "Start with systemctl --user start $unit"
