#!/bin/bash
set -u
H=$(cd "$(dirname "$0")/.." && pwd); MODEL=$(realpath "$1"); REQ=$(realpath "$2"); REF=$(realpath "$3")
W=$(mktemp -d); trap 'rm -rf "$W"' EXIT
IMG=ghcr.io/ggml-org/llama.cpp:server-cuda; HOG_IMG=localhost/aigearbox-builder:cuda13
heal() {
  podman run --rm --device nvidia.com/gpu=all -e LD_LIBRARY_PATH=/app -e AG_N_CPU_MOE=22 $1 -v $H/out/cuda13/ag_heal:/app/ag_heal:ro,Z \
    -v $(dirname $MODEL):/models:ro,Z -v $REQ:/req.json:ro,Z --entrypoint /app/ag_heal $IMG /models/$(basename $MODEL) memory 6 4096 90 /req.json
}
hog() {
  podman run --rm --device nvidia.com/gpu=all -v $H/out/cuda13/card_hog:/app/card_hog:ro,Z -v $W:/w:Z --entrypoint /app/card_hog $HOG_IMG "$@"
}
wait_for() { for i in $(seq 1 6000); do grep -q "$1" "$2" 2>/dev/null && return 0; sleep 0.05; done; return 1; }
judge() {
  grep "^aigearbox:" $W/$1.err
  python3 - "$REF" "$W/$1.json" "$1" "${2:-1}" <<'PY'
import json, sys
ref = json.load(open(sys.argv[1]))["tokens"]; r = json.load(open(sys.argv[2]))
same = next((i for i, (x, y) in enumerate(zip(r["ids"], ref)) if x != y), min(len(r["ids"]), len(ref)))
allowed = [int(x) for x in sys.argv[4].split()]
ok = same == len(ref) == len(r["ids"]) and r["restarts"] in allowed and r["state"] == "ready"
how = {0: "the worker asked the card for nothing more and answered whole", 1: "the worker was started again"}.get(r["restarts"], "")
print(f"{'PASS' if ok else 'FAIL'} {sys.argv[3]}: {len(r['ids'])} ids, the same as llama-server's for {same}, restarts {r['restarts']} ({how})")
sys.exit(0 if ok else 1)
PY
}
fails=0
heal "" > $W/A.json 2> $W/A.err & p=$!
wait_for "^ready:" $W/A.err; sleep 2; hog 0 30 > $W/A.hog 2>&1 & h=$!
wait $p; wait $h; grep card_hog $W/A.hog | head -1; judge A "0 1" || fails=$((fails + 1))
heal "-e AG_TEST_WORKER_DIES_AFTER=40" > $W/B.json 2> $W/B.err; judge B || fails=$((fails + 1))
heal "-e AG_TEST_WORKER_DIES_AFTER=40" > $W/C.json 2> $W/C.err & p=$!
wait_for "^ready:" $W/C.err; hog 8500 30 /w/trigger > $W/C.hog 2>&1 & h=$!
wait_for "^aigearbox: the worker ended" $W/C.err; touch $W/trigger
wait $p; wait $h; judge C || fails=$((fails + 1))
grep -q "cannot be placed again yet" $W/C.err || { echo "FAIL C: the worker was never made to wait for room"; fails=$((fails + 1)); }
echo "$([ $fails = 0 ] && echo ALL PASS || echo "$fails FAILED")"
exit $fails
