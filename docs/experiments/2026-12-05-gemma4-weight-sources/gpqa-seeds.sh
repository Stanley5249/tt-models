#!/usr/bin/env bash
# Serve one checkpoint and run GPQA (first 20) for each given sampling seed.
# Usage: gpqa-seeds.sh <label> <snapshot> <seed>...
set -euo pipefail
label=$1
snapshot=$2
shift 2
run=artifacts/checkpoint-choice-1205
qat="$HOME/.cache/huggingface/hub/models--google--gemma-4-26B-A4B-it-qat-q4_0-unquantized/snapshots/f1e06dc520982d9b9edd76859fdb7ab209449949"
for i in {1..60}; do
    ss -ltnH 'sport = :8000' | grep -q . || break
    sleep 2
done
if ss -ltnH 'sport = :8000' | grep -q .; then
    echo 'Port 8000 is busy'
    exit 1
fi
setsid env GEMMA4_MODEL="$snapshot" HF_HUB_OFFLINE=1 just serve-gemma4 --tokenizer "$qat" > "$run/serve-$label.log" 2>&1 &
server=$!
stop_server() {
    kill -TERM -- "-$server" 2>/dev/null || true
    wait "$server" || true
}
trap stop_server EXIT
for i in {1..300}; do
    if curl -fsS http://127.0.0.1:8000/v1/models > "$run/server-$label.json" 2>/dev/null; then
        break
    fi
    if ! kill -0 "$server" 2>/dev/null; then
        tail -80 "$run/serve-$label.log"
        exit 1
    fi
    sleep 3
done
test -s "$run/server-$label.json"
for seed in "$@"; do
    pixi run --script scripts/accuracy/gpqa_eval.py -- --count 20 \
        --sampling-seed "$seed" --out "$run/gpqa-$label-s$seed" > "$run/gpqa-$label-s$seed.log" 2>&1
    jq -c . "$run/gpqa-$label-s$seed/summary.json"
done
