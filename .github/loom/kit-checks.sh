#!/usr/bin/env bash
# The loom-skills kit's own checks on the fetched card in $WORK/card, against llama.cpp on the same GGUF. Called by run-card.sh.
# usage: kit-checks.sh gates|perf   (WORK, OUT, CARD, SDK, LLAMA_SHARD and SERVE_ARGS as in run-card.sh; LEVEL: the gate level, default full)
#   gates = the correctness gates and the admission of a full-context request
#   perf  = the kit's fixed workloads, four streams, a request that fills the context, cancel and reuse, repeatability; then llama.cpp on the same workloads
set -uo pipefail
mode=${1:?usage: kit-checks.sh gates|perf}
here=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?}" "${OUT:?}" "${CARD:?}"
KIT_COMMIT=115655e4c1b4433520d5fdc50bf75b4087c05418
LLAMA_BUILD=b1416

export LOOM_ROOT=$WORK/loomroot LOOM_KIT=$here/kit PYTHONDONTWRITEBYTECODE=1
export LOOM_SERVE_STATE=$WORK/state LLAMACPP_STATE=$WORK/llstate
# the weights stay on disk in part (Engram rows), so the kit's size check of the whole file does not apply
export LOOM_MEMORY_CAP_GIB=200
kit=$WORK/loom-skills
B=$kit/skills/loom-benchmark/scripts
SV=$kit/skills/loom-setup/scripts
pkg=$WORK/card
port=8170 lport=8130
url=http://127.0.0.1:$port lurl=http://127.0.0.1:$lport
mem=$(grep -oE 'memory_bytes=[0-9]+' <<< "$SERVE_ARGS" | cut -d= -f2)
read -r -a extra <<< "$(sed -E 's/--memory_bytes=[0-9]+//; s/--workers=[0-9]+//' <<< "$SERVE_ARGS")"
mkdir -p "$LOOM_SERVE_STATE" "$LLAMACPP_STATE" "$OUT"

step() { echo "== $* ($(date +%T))"; }
cleanup() {
    "$SV/stop.sh" card > /dev/null 2>&1
    "$B/llamacpp_server.sh" --stop $lport > /dev/null 2>&1
    cp "$LOOM_SERVE_STATE"/*.log "$LLAMACPP_STATE"/*.log "$LLAMACPP_STATE"/*.mem "$OUT/" 2> /dev/null
}
trap cleanup EXIT

step setup
git init -q "$kit" && git -C "$kit" fetch -q --depth 1 https://github.com/loom-fun/loom-skills.git $KIT_COMMIT && git -C "$kit" checkout -q FETCH_HEAD || exit 1
# hy41: every fixed probe prompt of the pinned kit is decisive for this model (its first token
# falls outside the probe's usable mass window), so both first-token penalty probes fail with
# "no probe prompt ... clear of the bar". Apply the branch's measured prompt extension; the
# first-token penalties themselves were verified directly against llama.cpp (sampling-probe/).
git -C "$kit" apply "$here/hy41-probe-prompts.patch" || exit 1
"$SV/install_loom.sh" "$LOOM_ROOT" "$SDK" > "$OUT/kit-install.log" 2>&1 || { tail -20 "$OUT/kit-install.log"; exit 1; }
export VENV=$LOOM_ROOT/.venv
T=$LOOM_ROOT/.tools/bin/python
LLAMACPP_DIR=$("$B/fetch_llamacpp.sh" "$WORK/llamacpp" $LLAMA_BUILD gfx1151 | tail -1) || exit 1
export LLAMACPP_DIR LLAMA_CACHE_BUILD=$LLAMA_BUILD
export LLAMACPP_EXTRA_ARGS="-fa on --no-warmup -lzm on --shard $PWD/$CARD/$LLAMA_SHARD"
"$T" "$B/machine_info.py" all > "$OUT/machine.json"

# loom-fetch installs what model.json names; the kit also reads llm_config.json, whose GGUF name must be this installation's file
cp --remove-destination "$CARD/llm_config.json" "$pkg/"
gguf=$("$T" - "$pkg" << 'PY'
import json, os, sys
f = os.path.join(sys.argv[1], "llm_config.json")
c = json.load(open(f))
c["gguf"] = os.path.join(sys.argv[1], "parameter", os.path.basename(c["gguf"]))
os.path.exists(c["gguf"]) or sys.exit("GGUF missing: " + c["gguf"])
json.dump(c, open(f, "w"), indent=1)
print(c["gguf"])
PY
) || exit 1
id=$("$T" -c "import json, sys; print(json.load(open(sys.argv[1]))['model_id'])" "$pkg/llm_config.json")
"$T" -c "import sys; sys.path.insert(0, sys.argv[1]); from card_lib import programs_sha256; print(programs_sha256(sys.argv[2]))" "$B/card" "$pkg" > "$OUT/programs_sha256.txt"
echo "programs $(cat "$OUT/programs_sha256.txt")"

serve() {
    "$SV/stop.sh" card > /dev/null 2>&1
    "$SV/serve.sh" card $port amdgpu "$mem" "$pkg/model.json" -- "${extra[@]}" | tail -3 && "$T" "$B/wait_model.py" "$url" --wait 600
}
llama_up() {  # llama_up SLOTS TOKENS [unified]; LLAMA_SPEC = drafting arguments
    "$B/llamacpp_server.sh" --stop $lport > /dev/null 2>&1
    LLAMACPP_ARGS_FILE=$OUT/llamacpp_args${LLAMA_SPEC:+-drafted}-np$1.txt "$B/llamacpp_server.sh" "$gguf" $lport "$@" | tail -3
}
check() {  # check NAME CMD...: runs one check, keeps its output, notes the exit status
    local name=$1; shift
    step "$name"
    (cd "$OUT" && "$@" > "$name.txt" 2>&1)
    local rc=$?
    tail -3 "$OUT/$name.txt" | cut -c1-600
    echo "| $name | $([ $rc = 0 ] && echo ok || echo "exit $rc") | $(tail -1 "$OUT/$name.txt" | tr '|' '/' | cut -c1-300) |" >> "$OUT/variants.md"
    return $rc
}
printf '| check | status | last line |\n|---|---|---|\n' > "$OUT/variants.md"
failed=

if [ "$mode" = gates ]; then
    serve || exit 1
    step "gates ${LEVEL:=full}"
    FORCE=1 LEVEL=$LEVEL "$B/gates.sh" "$pkg" "$url" "$gguf" "$WORK/bench" $lport 2>&1 | tee "$OUT/gates.out"
    [ "${PIPESTATUS[0]}" = 0 ] || failed+=" gates"
    grep -hE '^(GATES|CONTEXT_ADMIT)' "$OUT/gates.out" | sed 's/^/| gates | | /; s/$/ |/' >> "$OUT/variants.md"
    cp "$WORK"/bench/*.json "$WORK"/bench/*.jsonl "$WORK"/bench/*.log "$WORK"/bench/*.txt "$OUT/" 2> /dev/null
    tar -C "$WORK/bench" -czf "$OUT/llama_cache.tgz" llama_cache 2> /dev/null
else
    for i in 1 2 3; do
        serve || exit 1
        check "perf-$i" "$T" "$B/perf.py" "$url" card --model "$id" --no-campaign --thinking off --log perf_card.jsonl || failed+=" perf-$i"
        check "perf-long-$i" "$T" "$B/perf.py" "$url" card --model "$id" --no-campaign --thinking off --log perf_card.jsonl --long || failed+=" perf-long-$i"
        echo '{"session_end": "card"}' >> "$OUT/perf_card.jsonl"
    done
    serve || exit 1
    check c4_card "$T" "$B/c4_steady.py" "$url" 4 --model "$id" --thinking off --runs 3 || failed+=" c4"
    check fullctx "$T" "$B/ctx_admit.py" "$pkg" "$url" --complete || failed+=" fullctx"
    check over-capacity "$T" "$B/ctx_admit.py" "$pkg" "$url" --over-capacity || failed+=" over-capacity"
    check cancel-reuse "$T" "$B/cancel_reuse.py" "$pkg" "$url" --tokens 12000 --out cancel_reuse.json || failed+=" cancel-reuse"
    check longout "$T" "$kit/.github/scripts/r9700_func.py" "$url" "$id" "$OUT/longout.json" --max-tokens 4096 --only max_output_tokens || failed+=" longout"
    check determinism-alone "$T" "$B/determinism.py" "$url" --model "$id" --reps 5 --log determinism.jsonl || failed+=" determinism-alone"
    # requests that share a pass round differently, so a difference here is information, not a failure
    check determinism-4 "$T" "$B/determinism.py" "$url" --model "$id" --reps 5 --conc 4 --log determinism.jsonl
    check after "$T" "$B/wait_model.py" "$url" --wait 60 || failed+=" after"
    curl -s "$url/metrics" > "$OUT/loom-metrics.txt"
    "$SV/stop.sh" card

    for spec in "" "--spec-type draft-mtp --spec-draft-n-max 3"; do
        export LLAMA_SPEC=$spec
        tag=llama${spec:+-drafted}
        llama_up 1 36864 || { echo "| $tag | does not start | $(tail -1 "$LLAMACPP_STATE/llamacpp-$lport.log" | cut -c1-300) |" >> "$OUT/variants.md"; cp "$LLAMACPP_STATE/llamacpp-$lport.log" "$OUT/$tag-failed.log"; continue; }
        for i in 1 2; do
            check "$tag-perf-$i" "$T" "$B/perf.py" "$lurl" "$tag" --kind llama --no-campaign --thinking off --log "perf_$tag.jsonl"
            [ $i = 2 ] || check "$tag-perf-long-$i" "$T" "$B/perf.py" "$lurl" "$tag" --kind llama --no-campaign --thinking off --log "perf_$tag.jsonl" --long
            echo "{\"session_end\": \"$tag\"}" >> "$OUT/perf_$tag.jsonl"
        done
        cp "$LLAMACPP_STATE/llamacpp-$lport.log" "$OUT/$tag-np1.log"
        llama_up 4 16384 unified && check "$tag-c4" "$T" "$B/c4_steady.py" "$lurl" 4 --thinking off --runs 3
        cp "$LLAMACPP_STATE/llamacpp-$lport.log" "$OUT/$tag-np4.log"
    done
fi
[ -z "$failed" ] || { echo "::error::failed checks:$failed"; exit 1; }
