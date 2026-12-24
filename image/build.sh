#!/bin/sh
set -eu
img=$(cd "$(dirname "$0")" && pwd)
here=$(cd "$img/.." && pwd)
TORCH=${AG_TORCH:?set AG_TORCH to the folder that holds torch/, nvidia/ and cusparselt/}
ENGINE="$here/out/image-cuda13"
PROGRAMS="$here/out/cuda13/pytorch"
[ -x "$ENGINE/aigearbox" ] || { echo "the engine's device build is missing: build/build.sh image-cuda13" >&2; exit 1; }
CTX=$(mktemp -d "$here/out/image-context.XXXXXX"); trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/engine" "$CTX/torch"
cp -a "$ENGINE/aigearbox" "$ENGINE/libaigearbox_torch.so" "$ENGINE"/libggml*.so* "$ENGINE/limitations.json" "$ENGINE/licences.json" "$CTX/engine/"
cp "$here/LICENSE" "$here/NOTICE" "$CTX/engine/"
[ -d "$PROGRAMS" ] && cp -a "$PROGRAMS" "$CTX/engine/pytorch"
cp -a "$TORCH/torch/lib" "$CTX/torch/lib"
rm -f "$CTX/torch/lib/libtorch_python.so"
cp -a "$TORCH/nvidia" "$CTX/nvidia"
cp -a "$TORCH/cusparselt" "$CTX/cusparselt"
find "$CTX/nvidia" "$CTX/cusparselt" -type d -name '__pycache__' -prune -exec rm -rf {} +
find "$CTX/nvidia" "$CTX/cusparselt" -type f -name '*.py' -delete
podman build --build-arg APT_DAY="$(date -u +%F)" -f "$img/Containerfile" -t aigearbox:0.1.0 "$CTX"
echo "built aigearbox:0.1.0"
