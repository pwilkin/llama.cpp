#!/usr/bin/env bash
# Run a Loom card and/or llama.cpp on the same GGUF, one model in memory at a time.
# usage: run-card.sh probe|card|card-variants|steady|profile|profile-prefill|timeline|llama|card+llama|llama-variants
set -euo pipefail

TIMELINE=
mode=${1:?usage: run-card.sh probe|card|card-variants|steady|profile|profile-prefill|timeline|llama|card+llama|llama-variants}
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
LLAMA_ARGS=${LLAMA_ARGS:--ngl 99 -fa on -lzm on -c 16384 -np 1 -ub 1024}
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
        for f in /sys/class/drm/card*/device/hwmon/hwmon*/{power1_average,power1_input,freq1_input,temp1_input}; do
            [ ! -r "$f" ] || printf ' %s=%s' "$(basename "$f")" "$(cat "$f" 2>/dev/null)"
        done
        # CPU time of the server so far, in clock ticks
        [ -z "${1:-}" ] || awk '{printf " server_cpu_ticks=%d", $14 + $15}' "/proc/$1/stat" 2>/dev/null || true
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

fetch_card() {
    local source=$CARD
    if [ -d "$CARD" ]; then
        [ -f "$CARD/model.json" ] || fail "no model.json in $CARD"
        source=$CARD/model.json
        if [ -x "$CARD/prepare.sh" ]; then
            # makes parameter files that are too large for the repository, in a copy of the card
            cp -r "$CARD" "$WORK/card-source"
            source=$WORK/card-source/model.json
            "$venv/bin/pip" install -q numpy
            "$CARD/prepare.sh" "$WORK/card-source" "$venv/bin/python" 2>&1 | tee "$OUT/prepare.log"
        fi
        run_kernel_tests "$CARD"
    fi

    "$venv/bin/loom-fetch" "$source" ${PRESET:+--preset="$PRESET"} --no-input --cache="$WORK/fetch-cache" --output="$WORK/card" 2>&1 | tee "$OUT/fetch.log"
    # shellcheck disable=SC2086
    [ -z "${SETTINGS:-}" ] || python3 "$CARD/set.py" "$WORK/card" $SETTINGS
    cp "$WORK/card/model.json" "$OUT/"
}

# serves $WORK/card and runs the requests; $1 = suffix of the output files
serve_card() {
    local tag=${1:-} state= profile=()
    [ -z "$TIMELINE" ] || profile=("--device_profiling_output=$OUT/timeline$tag.ireeprof")
    # shellcheck disable=SC2086
    "$venv/bin/loom-serve" --model="$WORK/card" --device="amdgpu://?completion_spin_ns=${SPIN_NS:-4294967295}" --listen="127.0.0.1:$port" $SERVE_ARGS "${profile[@]}" > "$OUT/loom-serve$tag.log" 2>&1 &
    server_pid=$!
    sample_memory "$server_pid" > "$OUT/loom-memory$tag.log" &
    sampler_pid=$!

    for ((i = 0; i < LOAD_TIMEOUT; i++)); do
        kill -0 "$server_pid" 2>/dev/null || fail "loom-serve exited" "$OUT/loom-serve$tag.log"
        state=$(curl -s -m 5 "$url/v1/status" | jq -r '[.data[].loom.registration] | join(",")' 2>/dev/null || true)
        case $state in
            ready) break ;;
            *failed*)
                curl -s "$url/v1/status" > "$OUT/loom-status$tag.json"
                jq '.data[].loom | {error, diagnostics: .compilation.diagnostics}' "$OUT/loom-status$tag.json" >&2
                fail "the card did not register"
                ;;
        esac
        sleep 1
    done
    [ "$state" = ready ] || fail "loom-serve not ready after $LOAD_TIMEOUT s" "$OUT/loom-serve$tag.log"

    curl -s "$url/metrics" > "$OUT/loom-metrics-ready$tag.txt"
    # shellcheck disable=SC2086
    python3 "$here/client.py" run "$url" "$OUT/loom$tag.json" --check ${CLIENT_ARGS:-} || state=failed
    curl -s "$url/v1/status" > "$OUT/loom-status$tag.json"
    curl -s "$url/metrics" > "$OUT/loom-metrics$tag.txt"
    [ "$state" = ready ] || fail "Loom requests failed" "$OUT/loom-serve$tag.log"
    stop_server
}

run_card() {
    fetch_card
    serve_card
}

# the card, then the same weights with other programs or settings: variants.txt has a line "NAME DIRECTORY [KEY=VALUE...]" per variant:
# the directory's files replace the ones of the card, and the card's set.py applies the settings
run_card_variants() {
    local name dir settings SPIN_NS failed=
    CLIENT_ARGS=${CLIENT_ARGS:---only capital,sum,document,log,guide --bench --recall 15}
    [ -f "$CARD/variants.txt" ] || fail "no variants.txt in $CARD"
    fetch_card
    mv "$WORK/card" "$WORK/card-base"
    while read -r name dir settings; do
        [[ -z "$TIMELINE" || $name != *-b ]] || continue
        rm -rf "$WORK/card"
        cp -al "$WORK/card-base" "$WORK/card"
        (cd "$CARD/$dir" && find . -type f \( -name '*.loom' -o -name model.json -o -name llm_config.json \) -not -path './variants/*') | while read -r f; do
            cp --remove-destination "$CARD/$dir/$f" "$WORK/card/$f"
        done
        # SPIN_NS=N: how long the server watches for a completion before it sleeps; the other settings are the card's
        SPIN_NS=
        [[ $settings != SPIN_NS=* ]] || { SPIN_NS=${settings#SPIN_NS=}; SPIN_NS=${SPIN_NS%% *}; settings=${settings#SPIN_NS="$SPIN_NS"}; settings=${settings# }; }
        # shellcheck disable=SC2086
        [ -z "$settings" ] || python3 "$CARD/set.py" "$WORK/card" $settings
        echo "== variant $name"
        (trap stop_server EXIT; serve_card "-$name") || failed+=" $name"
    done < "$CARD/variants.txt"
    [ -z "$failed" ] || fail "failed variants:$failed"
}

# device time per kernel; $1 = client options, $2 = the token count to divide by (the profiler slows the server down, so the speeds of this mode are not results)
profile_card() {
    SERVE_ARGS+=" --device_profiling_mode=dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5 --print_device_statistics"
    CLIENT_ARGS=$1
    run_card
    python3 "$here/proftab.py" "$OUT/loom-serve.log" "$(jq "[.requests[].$2] | add" "$OUT/loom.json")" 80 | tee "$OUT/profile.txt"
}

# the start and end of every dispatch of one long prompt, for each variant (read the files with iree-profile)
run_timeline() {
    TIMELINE=1
    SERVE_ARGS+=" --device_profiling_mode=queue-events,dispatch-events,executable-metadata --device_profiling_flush_interval_ms=5"
    CLIENT_ARGS="--only document,log --once --max-tokens 8"
    run_card_variants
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
    "$LLAMA_SERVER" -m "$model" --host 127.0.0.1 --port "$port" --jinja "${shard[@]}" $LLAMA_ARGS > "$OUT/llama-server.log" 2>&1 &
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

# usage: try_variant NAME SERVER [ENV=VALUE...] -- ARGS...   (one short greedy request, the reply goes to variants.md)
try_variant() {
    local name=$1 server=$2 envs=() reply
    shift 2
    while [ "$1" != -- ]; do envs+=("$1"); shift; done
    shift
    env LD_LIBRARY_PATH="$(dirname "$server")" "${envs[@]}" "$server" -m "$model" --host 127.0.0.1 --port "$port" --jinja "${shard[@]}" -c 4096 -np 1 "$@" > "$OUT/variant-$name.log" 2>&1 &
    server_pid=$!
    for ((i = 0; i < 1200; i++)); do
        kill -0 "$server_pid" 2>/dev/null || break
        ! curl -sf -m 5 "$url/health" > /dev/null || break
        sleep 1
    done
    reply=$(curl -s -m 900 "$url/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"What is the capital of France? Answer in one word."}],"max_tokens":32,"temperature":0}' |
        jq -c '.choices[0].message | (.reasoning_content // "") + (.content // "") | .[0:160]' || true)
    echo "| $name | ${i} s | ${reply:-no reply} |" | tee -a "$OUT/variants.md"
    stop_server
}

run_variants() {
    local model shard=() release=$WORK/b1416 ours
    model=$(find_gguf)
    [ -z "$LLAMA_SHARD" ] || shard=(--shard "$PWD/$CARD/$LLAMA_SHARD")
    ours=$(realpath "$LLAMA_SERVER")

    mkdir -p "$release"
    curl -sfL -o "$release.zip" https://github.com/lemonade-sdk/llamacpp-rocm/releases/download/b1416/llama-b1416-ubuntu-rocm-gfx1151-x64.zip
    echo "fb8247357724a54e90ffac9487c7ed8f17ba59bee76ab3f03bd0e3c91f705b1a  $release.zip" | sha256sum -c
    (cd "$release" && cmake -E tar xf "$release.zip")
    release=$(find "$release" -name llama-server -type f | head -1)
    chmod +x "$release"

    printf '| variant | load | reply |\n|---|---|---|\n' > "$OUT/variants.md"
    try_variant b1416 "$release" -- -ngl 99 -fa on --no-warmup -lzm on
    try_variant branch-same-args "$ours" -- -ngl 99 -fa on --no-warmup -lzm on
    try_variant branch-unified "$ours" GGML_CUDA_ENABLE_UNIFIED_MEMORY=1 -- -ngl 99 -fa on --no-warmup -lzm on
    try_variant branch-no-host "$ours" -- -ngl 99 -fa on --no-warmup -lzm on -lm mmap --no-host
    try_variant branch-cpu "$ours" -- --device none --no-warmup -lzm on -lm mmap --no-repack -t 16
}

# peak rates of the device and of the prefill kernels of the card, on random data (no model is loaded)
run_roofline() {
    "$venv/bin/pip" install -q numpy
    "$venv/bin/python" "$here/roofline/bench.py" "$CARD/program/llm.loom" "$venv/bin" "$WORK/roofline" "$OUT/roofline.json" 2>&1 | tee "$OUT/roofline.txt"
}

# the kernels in ktest/<preset> (expert, fuse, hg, pool, dense, idx or tpack) against their reference, and their speed
run_kernel_test() {
    "$venv/bin/pip" install -q numpy
    local t=${PRESET:-expert} args=()
    if [ "$t" = fuse ]; then
        args=("$(grep -l '@g_hy_attn_h64_w512_c(' "$CARD"/variants/*/program/llm.loom | head -1)")
    fi
    "$venv/bin/python" "$here/ktest/$t.py" "$here/ktest/$t" "${args[@]}" "$venv/bin" "$WORK/ktest" 2>&1 | tee "$OUT/kernel-test.txt"
}

install_sdk
case $mode in
    probe) ;;
    card) run_card ;;
    card-variants) run_card_variants ;;
    steady) CLIENT_ARGS="--only capital,sum,document,log,guide --bench --recall 15 --steady"; run_card_variants ;;
    together) CLIENT_ARGS="--only capital --once --together"; run_card_variants ;;
    profile) profile_card "--only capital,code,polish --once" completion_tokens ;;
    profile-prefill) profile_card "--only document --once --max-tokens 8" prompt_tokens ;;
    timeline) run_timeline ;;
    llama) run_llama ;;
    card+llama) run_card; run_llama ;;
    llama-variants) run_variants ;;
    roofline) run_roofline ;;
    kernel-test) run_kernel_test ;;
    gates|kit-perf) fetch_card; export WORK OUT CARD SDK SERVE_ARGS LLAMA_SHARD; "$here/kit-checks.sh" "${mode#kit-}" ;;
    *) fail "unknown mode $mode" ;;
esac
