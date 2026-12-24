#!/usr/bin/env bash
# Run a Loom card and/or llama.cpp on the same GGUF, one model in memory at a time.
# usage: run-card.sh probe|card|llama|card+llama
set -euo pipefail

mode=${1:?usage: run-card.sh probe|card|llama|card+llama}
here=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?}" "${OUT:?}"
CARD=${CARD:-loom/hy41-flash}
PRESET=${PRESET:-}
CARD_GGUF=
CARD_SERVE_ARGS=
LLAMA_SHARD=
# shellcheck disable=SC1091
[ ! -f "$CARD/devlab.env" ] || . "$CARD/devlab.env"
GGUF=${GGUF:-${CARD_GGUF:-AngelSlim/Hy4.1-flash-GGUF:Hy4.1-flash-Q4_K_M-00001-of-00002.gguf}}
# the extra shard only fits the GGUF of the card
[ "$GGUF" = "$CARD_GGUF" ] || LLAMA_SHARD=
SDK=${SDK:-0.3.0}
SERVE_ARGS=${SERVE_ARGS:-${CARD_SERVE_ARGS:---pool_backing=fixed}}
LLAMA_SERVER=${LLAMA_SERVER:-build/bin/llama-server}
LLAMA_ARGS=${LLAMA_ARGS:--ngl 99 -lm mmap -lzm on --no-host -c 16384 -np 1 -ub 1024}
port=$(python3 -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
LOAD_TIMEOUT=${LOAD_TIMEOUT:-3600}

mkdir -p "$WORK" "$OUT"
export HF_HOME=$WORK/hf
# files over 50 GB need Xet, and a mirror or a disabled Xet on the runner breaks that
export HF_ENDPOINT=https://huggingface.co
unset HF_HUB_DISABLE_XET
[ -n "${HF_TOKEN:-}" ] || unset HF_TOKEN

venv=$WORK/venv
url=http://127.0.0.1:$port
server_pid=
sampler_pid=

stop_server() {
    [ -z "$sampler_pid" ] || kill "$sampler_pid" 2>/dev/null || true
    if [ -n "$server_pid" ]; then
        kill "$server_pid" 2>/dev/null || true
        wait "$server_pid" 2>/dev/null || true
    fi
    server_pid=
    sampler_pid=
}
trap stop_server EXIT

sample_memory() {
    while sleep 2; do
        awk -v t="$(date +%s)" '/^MemAvailable:/ {printf "%s mem_available_kib=%s", t, $2}' /proc/meminfo
        for f in /sys/class/drm/card*/device/mem_info_{vram,gtt}_used; do
            [ ! -r "$f" ] || printf ' %s=%s' "$(basename "$f")" "$(cat "$f")"
        done
        echo
    done
}

fail() {
    echo "::error::$1" >&2
    [ -z "${2:-}" ] || tail -n 60 "$2" >&2
    exit 1
}

install_sdk() {
    python3 -m venv "$venv"
    "$venv/bin/pip" install -q "hrx-loom[hf]==$SDK"
    "$venv/bin/loom-serve" --version 2>&1 | tee "$OUT/sdk.txt"
}

run_kernel_tests() {
    local dir=$1/test
    if [ -x "$dir/run.sh" ]; then
        LOOM_BIN=$venv/bin "$dir/run.sh" 2>&1 | tee "$OUT/kernel-tests.log"
    elif compgen -G "$dir/*.loom" > /dev/null; then
        for t in "$dir"/*.loom; do
            echo "== $t"
            "$venv/bin/loom-test" "$t" --device=amdgpu
        done 2>&1 | tee "$OUT/kernel-tests.log"
    else
        echo "no kernel tests in $dir"
    fi
}

run_card() {
    local source=$CARD state
    if [ -d "$CARD" ]; then
        [ -f "$CARD/model.json" ] || fail "no model.json in $CARD"
        run_kernel_tests "$CARD"
        source=$CARD/model.json
    fi

    "$venv/bin/loom-fetch" "$source" ${PRESET:+--preset="$PRESET"} --no-input --cache="$WORK/fetch-cache" --output="$WORK/card" 2>&1 | tee "$OUT/fetch.log"
    cp "$WORK/card/model.json" "$OUT/"

    # shellcheck disable=SC2086
    "$venv/bin/loom-serve" --model="$WORK/card" --device='amdgpu://?completion_spin_ns=4294967295' --listen="127.0.0.1:$port" $SERVE_ARGS > "$OUT/loom-serve.log" 2>&1 &
    server_pid=$!
    sample_memory > "$OUT/loom-memory.log" &
    sampler_pid=$!

    for ((i = 0; i < LOAD_TIMEOUT; i++)); do
        kill -0 "$server_pid" 2>/dev/null || fail "loom-serve exited" "$OUT/loom-serve.log"
        state=$(curl -s -m 5 "$url/v1/status" | jq -r '[.data[].loom.registration] | join(",")' 2>/dev/null || true)
        case $state in
            ready) break ;;
            *failed*)
                curl -s "$url/v1/status" > "$OUT/loom-status.json"
                jq '.data[].loom | {error, diagnostics: .compilation.diagnostics}' "$OUT/loom-status.json" >&2
                fail "the card did not register"
                ;;
        esac
        sleep 1
    done
    [ "$state" = ready ] || fail "loom-serve not ready after $LOAD_TIMEOUT s" "$OUT/loom-serve.log"

    python3 "$here/client.py" run "$url" "$OUT/loom.json" --check || fail "Loom requests failed" "$OUT/loom-serve.log"
    curl -s "$url/v1/status" > "$OUT/loom-status.json"
    stop_server
}

find_gguf() {
    local repo=${GGUF%%:*} file=${GGUF#*:} pattern
    if [ -f "$WORK/card/model.json" ]; then
        find -L "$WORK/card" -name "$(basename "$file")" | head -1 | grep . && return
    fi
    pattern=$(sed -E 's/-00001-of-([0-9]+)\.gguf$/-*-of-\1.gguf/' <<< "$file")
    "$venv/bin/hf" download "$repo" --include "$pattern" --local-dir "$WORK/gguf" >&2
    echo "$WORK/gguf/$file"
}

run_llama() {
    local model
    model=$(find_gguf)
    [ -f "$model" ] || fail "GGUF not found: $GGUF"

    local shard=()
    [ -z "$LLAMA_SHARD" ] || shard=(--shard "$PWD/$CARD/$LLAMA_SHARD")

    # shellcheck disable=SC2086
    GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 "$LLAMA_SERVER" -m "$model" --host 127.0.0.1 --port "$port" --jinja "${shard[@]}" $LLAMA_ARGS > "$OUT/llama-server.log" 2>&1 &
    server_pid=$!
    sample_memory > "$OUT/llama-memory.log" &
    sampler_pid=$!

    for ((i = 0; i < LOAD_TIMEOUT; i++)); do
        kill -0 "$server_pid" 2>/dev/null || fail "llama-server exited" "$OUT/llama-server.log"
        ! curl -sf -m 5 "$url/health" > /dev/null || break
        sleep 1
    done
    ((i < LOAD_TIMEOUT)) || fail "llama-server not ready after $LOAD_TIMEOUT s" "$OUT/llama-server.log"

    python3 "$here/client.py" run "$url" "$OUT/llama.json" || fail "llama.cpp requests failed" "$OUT/llama-server.log"
    stop_server
}

install_sdk
case $mode in
    probe) ;;
    card) run_card ;;
    llama) run_llama ;;
    card+llama) run_card; run_llama ;;
    *) fail "unknown mode $mode" ;;
esac
