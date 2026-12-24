# Limitations

## The engine

- AIGearbox runs models on an **NVIDIA graphics card** (CUDA 13, a driver of 580 or newer); it never runs a model on the processor alone.
- It runs on **Linux** on x86-64; its device image is Ubuntu 24.04.
- The default build targets the RTX 30 series (`sm_86`); another card needs its own `CMAKE_CUDA_ARCHITECTURES` at build time.
- A model it does not know the family of is refused at its check, before anything is fetched.
- A model whose experts are read from an NVMe drive writes more slowly than one held in memory; one that would write fewer than 10 words
  a second there is not offered.
- A model's licence must be accepted on the computer before it is used (`aigearbox licence accept <model>`).

## Each model

What each model can do and what it is not good at, as `aigearbox limitations` prints them.

### Demucs v4 (dl.fbaipublicfiles.com/demucs/hybrid_transformer:955717e8-8726e21a.th)

It can:
- Takes the voice or an instrument out of a song, or gives each alone

### LatentSync 1.5 (hf.co/ByteDance/LatentSync-1.5:latentsync_unet.pt)

It can:
- Makes the lips of a person in a film follow a recorded line

### Wan 2.2 5B (hf.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers:transformer/diffusion_pytorch_model.safetensors)

It can:
- Films people naturally from a description, their faces, skin and light, up to 5 minutes in one clip
- Starts from a picture of yours
- Passes through several pictures of yours

### DreamShaper (hf.co/Lykon/DreamShaper:DreamShaper_8_pruned.safetensors)

It can:
- Paints a picture from a description, small and quick, in an artistic style

### ACE-Step 1.5 turbo (hf.co/Serveurperso/ACE-Step-1.5-GGUF:acestep-v15-turbo-Q8_0.gguf)

It can:
- Composes songs with the lyrics you give, and music without words, up to 10 minutes
- Takes the sound of a recording of yours as an example for a new tune: its instruments, its singer's colour
- Joins 2 to 4 recordings of yours into one tune, the stretches between them made new

### Whisper large-v3 turbo (hf.co/ggerganov/whisper.cpp:ggml-large-v3-turbo.bin)

It can:
- Writes down what is said, in about 100 languages

### Qwen4 35B-A3B (hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M)


### Kokoro 82M (hf.co/hexgrad/Kokoro-82M:kokoro-v1_0.pth)

It can:
- Speaks in its own ready voices, very fast

### Z-Image Turbo (hf.co/leejet/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K.gguf)

It can:
- Paints a picture from a description, short words in it readable
- Makes a variation of a picture of yours: the same scene, its details painted anew

### Qwen3.5 9B (hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M)

It can:
- Writes, reasons and uses tools
- Reads pictures, with its picture part beside it

### LLaVA 7B (llava:7b)


### Tev1 4B (tev1:4b)

It can:
- Checks messages against policies and chooses how an agent thinks

