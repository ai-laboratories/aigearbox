#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
variant=${1:?usage: build/build.sh cpu|cuda13|cuda12|image-cuda13}
cuda=""
case "$variant" in
    cpu)    base=docker.io/library/ubuntu:24.04 ;;
    cuda13) base=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 ;;
    cuda12) base=docker.io/nvidia/cuda:12.8.1-devel-ubuntu24.04 ;;
    image-cuda13) base=docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04 ;;
    *) echo "no variant called $variant: cpu, cuda13, cuda12 or image-cuda13" >&2; exit 2 ;;
esac
[ "$variant" = cpu ] || cuda="-DAG_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined"
cpu_level="-DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON"
case "$variant" in image-*) cpu_level="-DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON" ;; esac
jobs=${AG_JOBS:-$(( $(nproc) / 2 > 0 ? $(nproc) / 2 : 1 ))}
torch_mount="" torch_arg=""
if [ -n "${AG_TORCH:-}" ] && [ "$variant" != cpu ]; then
    torch_mount="-v $(dirname "$AG_TORCH"):/torchroot:ro,Z" torch_arg="-DAG_TORCH=/torchroot/$(basename "$AG_TORCH")"
fi
builder=${variant#image-}
podman build -q -f "$here/build/Containerfile.builder" --build-arg BASE="$base" -t "aigearbox-builder:$builder" "$here/build" >/dev/null
podman run --rm -v "$here:/src:Z" $torch_mount "aigearbox-builder:$builder" sh -c \
    "cmake -S /src -B /src/out/$variant -G Ninja -DCMAKE_BUILD_TYPE=Release $cpu_level $cuda $torch_arg >/src/out/$variant.cmake.log 2>&1 \
       || { tail -30 /src/out/$variant.cmake.log; exit 1; }; \
     cmake --build /src/out/$variant -j $jobs >/src/out/$variant.build.log 2>&1 \
       || { grep -E 'error|FAILED|undefined' /src/out/$variant.build.log | head -40; exit 1; }"
echo "built $variant into out/$variant"
