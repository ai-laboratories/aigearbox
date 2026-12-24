#!/bin/sh
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
variant=${1:?usage: build/road_pytorch.sh cuda13|cuda12 [kokoro|wan-video|ltx-video|dreamshaper|demucs|lips]}
which=${2:-all}
env=${AG_ROAD_ENV:?AG_ROAD_ENV names a folder with PyTorch and kokoro installed}
nvcc=${AG_ROAD_NVCC:?AG_ROAD_NVCC names a folder with nvidia-cuda-nvcc-cu12 installed}
podman build -q -f "$here/../image/pytorch-road/Containerfile" -t aigearbox-road-pytorch "$here/../image/pytorch-road" >/dev/null
cuda_home='mkdir -p /tmp/cuda/include /tmp/cuda/lib64
    for f in /env/nvidia/cuda_runtime/include/* /nvcc/nvidia/cuda_nvcc/include/*; do ln -sfn "$f" /tmp/cuda/include/; done
    ln -sf /env/nvidia/cuda_runtime/lib/libcudart.so.12 /tmp/cuda/lib64/libcudart.so
    ln -sf "$(ls /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib64/libcuda.so.1 /usr/lib/wsl/drivers/*/libcuda.so.1 2>/dev/null | head -1)" /tmp/cuda/lib64/libcuda.so
    export TRITON_LIBCUDA_PATH=/tmp/cuda/lib64    # Triton links -lcuda there: WSL gives libcuda.so.1 alone, in a folder of its driver
    arch=$(python -c "import torch; print(\"sm_%d%d\" % torch.cuda.get_device_capability())")'
if [ "$which" = all ] || [ "$which" = kokoro ]; then
files=${AG_ROAD_KOKORO:?AG_ROAD_KOKORO names a folder with kokoro-v1_0.pth, config.json and af_heart.pt}
out="$here/out/$variant/pytorch/kokoro"
mkdir -p "$out"
podman run --rm --device nvidia.com/gpu=all -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/env -e HOME=/tmp -e CUDA_HOME=/tmp/cuda \
    -v "$here/road/pytorch:/road:ro,Z" -v "$files:/k:ro,Z" -v "$out:/out:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    python /road/kokoro_export.py /k/kokoro-v1_0.pth /k/config.json /k/af_heart.pt "/out/$arch" float16 2>&1 \
        | grep -E "^(text|voice) |Error|error:" | cut -c1-200'
echo "built Kokoro's packages into out/$variant/pytorch/kokoro"
fi
if [ "$which" = all ] || [ "$which" = wan-video ]; then
wan=${AG_ROAD_WAN:?AG_ROAD_WAN names a folder with the files of Wan 2.2}
ltx_env=${AG_ROAD_LTX_ENV:?AG_ROAD_LTX_ENV names a folder with diffusers and transformers installed}
out="$here/out/$variant/pytorch/wan-video"
mkdir -p "$out"
for part in encode decode words net; do
podman run --rm --device nvidia.com/gpu=all -v "$ltx_env:/ltxenv:ro,Z" -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/ltxenv:/env -e PYTHONDONTWRITEBYTECODE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e HOME=/tmp -e CUDA_HOME=/tmp/cuda -v "$here/road/pytorch:/road:ro,Z" -v "$wan:/w:ro,Z" -v "$out:/out:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    python /road/wan_export.py /w/fastwan/transformer/diffusion_pytorch_model.safetensors /w/companions/Wan2.2-TI2V-5B-Q8_0.gguf /w/companions/umt5-xxl-encoder-Q8_0.gguf \
        /w/companions/lighttaew2_2_v2.safetensors /w/fastwan/vae "/out/$arch" '"$part"' 2>&1 | grep -E "^(words|net|encode|decode):|Error" | cut -c1-300
    rm -f "/out/$arch/road.json"'
done
echo "built Wan 2.2's programs into out/$variant/pytorch/wan-video"
fi
if [ "$which" = all ] || [ "$which" = ltx-video ]; then
ltx=${AG_ROAD_LTX:?AG_ROAD_LTX names a folder with LTX-Video's files as the platform's step lays them, its dumps in ref/ and ref_i2v/}
ltx_env=${AG_ROAD_LTX_ENV:?AG_ROAD_LTX_ENV names a folder with diffusers, transformers and bitsandbytes installed}
out="$here/out/$variant/pytorch/ltx-video"
mkdir -p "$out"
podman run --rm --device nvidia.com/gpu=all -v "$ltx_env:/ltxenv:ro,Z" -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/ltxenv:/env \
    -e HOME=/tmp -e CUDA_HOME=/tmp/cuda -v "$here/road/pytorch:/road:ro,Z" -v "$ltx:/l:ro,Z" -v "$out:/out:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    mkdir -p "/out/$arch"
    for part in ltx_t5_export ltx_export ltx_vae_export; do
        python /road/$part.py /l "/out/$arch" /l/ref 2>&1 | grep -E "beside|found|compiled|Error|error:" | cut -c1-200
    done
    python /road/ltx_vae_encode_export.py /l "/out/$arch" /l/ref_i2v 2>&1 | grep -E "beside|found|compiled|Error|error:" | cut -c1-200
    rm -f "/out/$arch/road.json"'
echo "built LTX-Video's programs into out/$variant/pytorch/ltx-video"
fi
if [ "$which" = all ] || [ "$which" = dreamshaper ]; then
ds=${AG_ROAD_DREAMSHAPER:?AG_ROAD_DREAMSHAPER names a folder with DreamShaper_8_pruned.safetensors, its dumps in ref/}
ltx_env=${AG_ROAD_LTX_ENV:?AG_ROAD_LTX_ENV names a folder with diffusers and transformers installed}
out="$here/out/$variant/pytorch/dreamshaper"
mkdir -p "$out"
podman run --rm --device nvidia.com/gpu=all -v "$ltx_env:/ltxenv:ro,Z" -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/ltxenv:/env \
    -e HOME=/tmp -e CUDA_HOME=/tmp/cuda -v "$here/road/pytorch:/road:ro,Z" -v "$ds:/d:ro,Z" -v "$out:/out:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    mkdir -p "/out/$arch"
    python /road/dreamshaper_export.py /d/DreamShaper_8_pruned.safetensors "/out/$arch" /d/ref 2>&1 | grep -E "beside|found|compiled|Error|error:" | cut -c1-200
    python /road/dreamshaper_schedule.py "/out/$arch"
    rm -f "/out/$arch/road.json"'
echo "built DreamShaper's programs into out/$variant/pytorch/dreamshaper"
fi
if [ "$which" = all ] || [ "$which" = demucs ]; then
dm=${AG_ROAD_DEMUCS:?AG_ROAD_DEMUCS names a folder with the Demucs v4 files from Meta}
dm_env=${AG_ROAD_DEMUCS_ENV:?AG_ROAD_DEMUCS_ENV names a folder with the Demucs code and its packages}
out="$here/out/$variant/pytorch/demucs"
mkdir -p "$out"
podman run --rm --device nvidia.com/gpu=all -v "$dm_env:/denv:ro,Z" -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/denv:/env \
    -e HOME=/tmp -e CUDA_HOME=/tmp/cuda -v "$here/road/pytorch:/road:ro,Z" -v "$dm:/w:ro,Z" -v "$out:/out:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    python /road/demucs_export.py /w "/out/$arch" 2>&1 | grep -E "beside|Error|error:" | cut -c1-300'
echo "built Demucs' programs into out/$variant/pytorch/demucs"
fi
if [ "$which" = all ] || [ "$which" = lips ]; then
ls_=${AG_ROAD_LIPS:?AG_ROAD_LIPS names a folder with LatentSync, MuseTalk, their VAE and the two face models}
ltx_env=${AG_ROAD_LTX_ENV:?AG_ROAD_LTX_ENV names a folder with diffusers and transformers installed}
out="$here/out/$variant/pytorch"
mkdir -p "$out/latentsync" "$out/latentsync-512" "$out/musetalk" "$out/faces"
podman run --rm --device nvidia.com/gpu=all -v "$ls_/road_extra:/extra:ro,Z" -v "$ltx_env:/ltxenv:ro,Z" -v "$env:/env:ro,Z" -v "$nvcc:/nvcc:ro,Z" -e PYTHONPATH=/ltxenv:/env:/extra \
    -e HOME=/tmp -e CUDA_HOME=/tmp/cuda -v "$here/road/pytorch:/road:ro,Z" -v "$ls_/latentsync:/ls:ro,Z" -v "$ls_/latentsync16:/new:ro,Z" -v "$out/latentsync-512:/wide:Z" -v "$ls_/musetalk:/mt:ro,Z" -v "$ls_/vae:/vae:ro,Z" -v "$ls_/faces:/faces:ro,Z" -v "$out/latentsync:/out:Z" -v "$out/musetalk:/quick:Z" \
    -v "$out/faces:/found:Z" aigearbox-road-pytorch sh -c '
    '"$cuda_home"'
    python /road/latentsync_export.py /ls /ls/checkpoints/latentsync_unet.pt /vae /ls/checkpoints/whisper/tiny.pt "/out/$arch" 2>&1 | grep -E "^(unet|encode|decode|hear):|Error" | cut -c1-300
    AG_LIPS_SIDE=512 python /road/latentsync_export.py /ls /new/latentsync_unet.pt /vae /ls/checkpoints/whisper/tiny.pt "/wide/$arch" 2>&1 | grep -E "^(unet|encode|decode|hear):|Error" | cut -c1-300
    python /road/musetalk_export.py /mt/models/musetalkV15/unet.pth /mt/models/musetalkV15/musetalk.json /vae /ls/checkpoints/whisper/tiny.pt /ls "/quick/$arch" 2>&1 | grep -E "^(unet|encode|decode|hear):|Error" | cut -c1-300
    python /road/faces_export.py /faces/yunet.onnx /faces/mesh.onnx "/found/$arch" 2>&1 | grep -E "^(find|mesh)|Error" | cut -c1-300'
echo "built LatentSync's and MuseTalk's programs into out/$variant/pytorch/latentsync and musetalk, the face models' into out/$variant/pytorch/faces"
fi
