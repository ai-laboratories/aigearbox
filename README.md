<p align="center">
  <img src="docs/assets/banner-ai-laboratories.png" alt="AI Laboratories" width="860" />
</p>

<h1 align="center">AIGearbox</h1>

<p align="center"><strong>A multimodal inference engine: language, vision, speech, image, video and music models served side by side from one process, behind an OpenAI-compatible API.</strong></p>

<p align="center">
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/license-Apache%202.0%20%2B%20AI%20Laboratories%20Restriction-818cf8.svg" /></a>
  <img alt="NVIDIA CUDA 13" src="https://img.shields.io/badge/NVIDIA-CUDA%2013-76b900.svg" />
  <img alt="written in C" src="https://img.shields.io/badge/written%20in-C%20on%20ggml-3b82f6.svg" />
  <img alt="OpenAI compatible" src="https://img.shields.io/badge/API-OpenAI%20compatible-c084fc.svg" />
  <img alt="modalities" src="https://img.shields.io/badge/modalities-12-f59e0b.svg" />
</p>

---

## About

AIGearbox is an inference server for local GPUs, in the same class as **Ollama** and **vLLM**: models are pulled by name,
served over an OpenAI-compatible HTTP API and driven from a CLI. Where those engines serve language models, AIGearbox serves
**every modality at the same time**: chat and reasoning models, vision and OCR, embeddings, speech recognition, speech synthesis
and voice cloning, image generation and editing, video generation, music generation, lip sync, source separation and decision
models, each in its own worker process on the same GPU. To our knowledge it is the only engine that runs all of these modalities
and their ML models concurrently, in one server.

It is written in C on [ggml](https://github.com/ggml-org/ggml), with libtorch for the families compiled per GPU architecture. Every
model family was ported from its reference implementation and verified against it: language models token for token against
llama.cpp b12826, vision towers bit for bit, speech synthesis sample for sample, embeddings to a cosine of 0.9999.

**AIGearbox is fast with:**

- **Mixture-of-experts offload**: dense layers on the GPU, expert weights in pinned host memory or streamed from an NVMe drive,
  placed per layer by a fit check (Qwen 4 35B-A3B at up to 131K context on a 12 GB card)
- **Multi-token prediction**: the model's own MTP layer drafts up to three tokens, verified in one forward pass, rolled back
  without recomputation (Qwen 4 35B-A3B: 38 to 40 tok/s, 48 to 57 with MTP on structured output)
- **Paged KV cache** in shared blocks, 8-bit by default and 16-bit as the exact setting, shared prefixes stored once,
  preemption by recompute when the pool is full
- **Continuous batching** with llama-server's slot loop; mixture-of-experts prompts read in 4,096-token passes
  (a 65K prompt in 68 s against 175 s at 512)
- **Prompt cache in RAM and on NVMe** that survives restarts (an 885-token conversation restored in 128 ms instead of 2.6 s)
- **Sparse attention block reads** for Qwen 4 with a hot-block pool (+9.4% decode at 55K tokens)
- **Fused CUDA kernels**: FlashAttention 2 and bit-exact fusions for diffusion, fused mHC for SenseNova-Loop

**AIGearbox is flexible with:**

- **Mosaic**: every model on one GPU, swapped in as requests need them, the main model brought back between calls
  ([how it works](#mosaic))
- **Positions**: route requests by role (`main`, `vision`, `stt`, `tts`, `image`, `video`, `music`, `lipsync`, `classifier` or
  your own) instead of by model name; every position's model is also exposed as a tool for agents
- **OpenAI-compatible API**: chat, completions, embeddings, audio, images, with `tools`, `tool_choice`,
  `parallel_tool_calls`, `response_format`, JSON Schema and GBNF grammars, streaming, `reasoning_effort`
- **Model pulls by name** from Hugging Face (`hf.co/<org>/<repo>:<quant>`) or Ollama's library, split GGUFs opened as one,
  projectors and MTP layers fetched alongside, resumable downloads
- **Fit checks before download**: the GGUF header is read with ranged requests and the placement on GPU, RAM and NVMe is computed
  in under 5 s; a full-context fit test sizes the context window before first use
- **Formats**: GGUF with all its quantization types, safetensors (FP32, FP16, BF16, FP8 E4M3), PyTorch `.pth`/`.pt`
- **Operations**: self-healing workers (a crashed worker restarts and its requests re-run with identical output), a live view of
  every request, a licence gate per model, a built-in agent, and a console with a help page for every command

### Memory-safe loading: no out-of-memory at load or mid-request

Out-of-memory failures are the most common way local inference breaks. Ollama splits a model that does not fit onto the CPU,
or fails with an out-of-memory error once loading has begun; vLLM fails at start-up when the KV cache cannot hold the context it
was configured for. AIGearbox admits a model only when it fits, places it across GPU, RAM and NVMe according to its architecture,
and states the arithmetic when it does not fit:

- **Placement computed from the architecture**, tensor by tensor, before a byte is loaded: the weights of each layer, the expert
  weights of each layer for mixtures of experts, the KV cache by attention type (full, sliding window, linear or recurrent
  state), the vision and audio towers, and the measured working memory of the largest forward pass, against the GPU's free
  memory with 256 MiB and 5% of the card always kept free.
- **Three placements**, never an automatic spill: GPU only; GPU and pinned host RAM (the experts of the first layers first);
  GPU, RAM and NVMe (experts read from the model file on an NVMe drive). The engine detects the drive itself and refuses NVMe
  placement on any other storage.
- **Checked before download**: the same computation runs on the GGUF header, read with ranged requests
  (`aigearbox check`, `POST /aigearbox/check`), and `aigearbox suggest` lists only the models that fit the machine.
- **Sized before first use**: a fit test reads a whole context and writes at its end, and keeps the largest context the machine
  reads within three minutes and writes at 10 tokens/s or more.
- **A refusal states the arithmetic**, for example: *the model needs 10.14 GiB on the card (its weights 4.75, its state for 1 slot
  of 139,264 tokens 4.66, the working memory of its largest pass 0.73) and the card has 11.52 GiB free, 2.61 of it kept.*
- **Under Mosaic**, the room each resident model holds, and the memory it will still claim at its next job, are counted before a
  swap; a job that fails for room is retried once with 1 GiB more.

## Modalities

| Modality | Models | Endpoint |
|---|---|---|
| [Chat, reasoning, tool calls](#chat-reasoning-and-tool-calls) | 54 architectures, 162 models offered | `/v1/chat/completions`, `/v1/completions` |
| [Vision](#vision-and-ocr) | Qwen 4, Qwen3.5, Gemma 4, Qwen3-VL, Qwen2.5-VL, Gemma 3/3n, LLaVA, MiniCPM-V, ... | `/v1/chat/completions` |
| [OCR](#vision-and-ocr) | GLM-OCR, DeepSeek-OCR 3B | `/v1/chat/completions` |
| [Embeddings](#embeddings) | EmbeddingGemma 2, Qwen3-Embedding, bge-m3, nomic, mxbai, all-minilm | `/v1/embeddings` |
| [Speech recognition](#speech-recognition) | Whisper large v3 turbo, Parakeet TDT 0.6B v2, LFM3-Audio | `/v1/audio/transcriptions`, `/v1/audio/translations` |
| [Speech synthesis, voice cloning](#speech-synthesis-and-voice-cloning) | Kokoro 82M, Qwen3 TTS 1.7B, OmniVoice, LFM3-Omni | `/v1/audio/speech`, `/v1/audio/voices` |
| [Image generation and editing](#image-generation-and-editing) | Z-Image Turbo, FLUX.2 klein 4B, DreamShaper | `/v1/images/generations` |
| [Video generation](#video-generation) | LTX-Video 0.9.8 2B, Wan 2.2 5B | `/video` |
| [Music generation](#music-generation) | ACE-Step 1.5 (turbo, XL turbo, XL base), Stable Audio 3 Medium | `/v1/sound-generation` |
| [Lip sync](#lip-sync) | LatentSync 1.5 and 1.6, MuseTalk 1.5 | `/v1/video/lip-sync` |
| [Source separation](#source-separation) | Demucs v4 (4 and 6 stems) | `/v1/audio/separate` |
| [Decision models](#decision-models) | Tev1 4B | `/v1/systemone` |

### Chat, reasoning and tool calls

- **54 architectures**: Qwen 4, Qwen3.5 (dense and MoE), Qwen3, Qwen3-Next, Qwen3-MoE, Qwen2/2.5, SenseNova-Loop, NVIDIA Dory2.0
  (looped, 1 to 4 loops a token), Gemma 2/3/3n/4,
  Llama 2/3.x/4, Mistral, Mixtral, Ministral 3, gpt-oss, DeepSeek V2/V3/R1/Coder-V2, GLM-4 and GLM-4.7-Flash, ChatGLM,
  Granite (dense, MoE, Mamba-2 hybrid), Phi-2/3, OLMo 2/3, OLMoE, SmolLM3, StarCoder 1/2, Command R, Cohere 2, EXAONE, StableLM,
  Falcon, InternLM2, LFM2/2-MoE/3, Nemotron and Nemotron-H (dense, MoE, Omni), Inkling 2.
- **119 of Ollama's 120 most-pulled models** run as Ollama publishes them; 161 models are offered by position.
- **Verified against llama.cpp b12826**: all 362 tensors of Qwen3.5-35B-A3B's 40 layers and its logits match to the last digit;
  generations 90/90 identical to llama-server, 256/256 to `llama_decode`; tokenizer 27/27; chat templates 22/22 byte for byte;
  seeded sampling 90/90; 2 and 4 concurrent conversations 90/90.
- **Structured output**: llama.cpp's PEG chat parser, JSON-Schema-to-grammar and grammar engine ported to C: 54/54 grammars and
  119/119 JSON schemas byte for byte identical to llama-server's, 83/83 parse cases over 7,196 streamed steps.
- **One response shape for every family**: reasoning in `reasoning`, calls in `tool_calls`; Ollama's renderers and parsers
  ported (279,392 of 279,392 cases identical to Ollama v0.40.21).
- Long conversations past the context window are trimmed from the start, 10,000 tokens at a time; generation stops within 0.7 s
  of a client disconnect.

### Vision and OCR

- The main model reads images itself where it has a vision tower: Qwen 4, Qwen3.5, SenseNova-Loop, Gemma 4 12B and E2B,
  Qwen3-VL, Qwen2.5-VL, Gemma 3, Gemma 3n (MobileNet-V5), LLaVA, LLaVA-Llama3, LLaVA-Phi3, Moondream 2, Granite 3.2 Vision,
  MiniCPM-V 2.6, LFM2.5-VL, LFM3-VL, Nemotron 3 Omni.
- Vision towers bit for bit identical to llama.cpp's for Gemma 4 12B, Gemma 4 E2B and Qwen3-VL; the others produce the same
  tokens as llama-server with `--mmproj`.
- **OCR**: GLM-OCR and DeepSeek-OCR 3B (SAM-B and CLIP-L), the same output as llama-server.

### Embeddings

| Model | Verified against llama-server `--embedding` |
|---|---|
| all-minilm, nomic-embed-text, mxbai-embed-large, bge-m3 | 21/21, cosine 0.99999 |
| Qwen3-Embedding 0.6B | cosine ≥ 0.99959 |
| nomic-embed-text-v2-moe | lowest cosine 0.9999741 |
| EmbeddingGemma | cosine 0.9999831 |
| EmbeddingGemma 2 (text, images, audio) | text lowest 0.99926; text with an image 0.99993; a recording 0.99996 |

### Speech recognition

| Model | Result | Reference |
|---|---|---|
| Whisper large v3 turbo | 15/15 identical lines, timings and words; 71 s of audio in 1.05 s, 1,810 MiB of VRAM | whisper.cpp: 1.20 s, 1,944 MiB |
| Parakeet TDT 0.6B v2 (English) | 10.4 min in 6.5 s, 33 min in 9.0 s, 65 min at 4.87 GB peak | parakeet.cpp: 1.15 to 1.6 times slower, long recordings do not fit in 12 GB |
| LFM3-Audio, LFM3-Omni | recordings up to an hour | llama-server |
| Gemma 4 E2B | audio in the chat model itself, first token 0.319 s after a 44 s recording | llama-server: 0.388 s |

Input in any format ffmpeg reads; output as `json`, `text`, `srt`, `vtt` or `verbose_json`; translation to English at
`/v1/audio/translations`.

### Speech synthesis and voice cloning

| Model | Result | Reference |
|---|---|---|
| Kokoro 82M (libtorch) | first sentence in 53 ms; 24 s of speech in 158 ms; 54 voices; own C phonemizer, no espeak-ng | PyTorch: 131 ms, 328 ms |
| Qwen3 TTS 1.7B CustomVoice | 8/8 sample-identical, 0.972 of the time; 9 voices | qwentts.cpp |
| OmniVoice (BF16, Q8_0) | 8/8 sample-identical, 0.639 of the time; 646 languages; any length | omnivoice.cpp |
| OmniVoice voice cloning | a voice from a recording of up to 15 s, made in 57 ms; 15/15 sample-identical | omnivoice.cpp: 63 ms |
| LFM3-Omni | speech in its own voice, 142,076 of 142,080 samples identical at temperature 0 | llama-server |

Output as WAV or PCM, and MP3, Opus, AAC or FLAC through ffmpeg.

### Image generation and editing

| Model | Result | Reference |
|---|---|---|
| Z-Image Turbo | 1024×1024 in 16.5 s; variations of an input image | stable-diffusion.cpp: 19.2 s |
| FLUX.2 klein 4B | 6.2 s; up to 4 input images (3 combined at 1344×768 in 30 s, one edited in 12.6 s) | stable-diffusion.cpp: 6.5 s |
| DreamShaper (SD 1.5, libtorch) | 512×512 in 3.0 s | diffusers: 3.13 s |

### Video generation

Clips of **up to 5 minutes**, 5 seconds by default. Long clips are generated in overlapping windows of 32 latent frames every 29,
each conditioned on the end of the previous one, the seams cross-faded and the colours held across the whole clip, encoded to
H.264 while decoding.

| Model | Result | Reference |
|---|---|---|
| LTX-Video 0.9.8 distilled 2B | 10 s at 768×512 in 28.4 s; 20 s in 61 s; from an image in 28.7 s; up to 10 key images, each at its own second | diffusers: 57 s, 58.1 s |
| Wan 2.2 5B (7/10 FastWan 2.2, 3/10 the base model, 8-bit) | 1280×704; 3.7 s in 101.9 s, 5 s in 99 s, 10 s in 179 s; 3.5 GB of VRAM with RAM offload | diffusers: 255.8 s |

### Music generation

Pieces of **up to 10 minutes**. ACE-Step writes 10 minutes in one pass; Stable Audio writes 380 s a pass and continues by its own
inpainting, each pass keeping the last 127 s of the previous one and cross-fading over 3 s.

| Model | Result | Reference |
|---|---|---|
| ACE-Step 1.5 turbo | 30 s in 1.99 s; a 45 s song with lyrics in 3.07 s | acestep.cpp: 2.49 s, 3.57 s |
| ACE-Step 1.5 XL turbo | 30 s in 2.6 s; 10 minutes in 71.1 s | acestep.cpp: 4.0 s, 72.1 s |
| ACE-Step 1.5 XL base | 32 guided steps in 7.9 s | acestep.cpp: 8.3 s |
| Stable Audio 3 Medium | 30 s in 1.63 s; 600 s in 31.4 s | audio.cpp: 2.20 s |

One set of operations on a person's own recording (1 to 600 s) for every model: `continue`, `rework`, `redo` a stretch, `add`
parts and `pull_out` one of 12 parts; lyrics sung by ACE-Step; several recordings joined into one piece; a recording as a style
reference.

### Lip sync

LatentSync 1.5, LatentSync 1.6 (512×512 face) and MuseTalk 1.5. LatentSync's SyncNet scores 10.88 / 6.99 against its makers'
10.97 / 7.11; a 4 s shot in 23 to 28 s. Cold runs: MuseTalk 15.0 s against its makers' 40.7 s, LatentSync 29.5 s against 77.4 s.
Faces found with YuNet and MediaPipe.

### Source separation

Demucs v4 on libtorch, `htdemucs` (4 stems) and `htdemucs_6s` (adds guitar and piano): 56 to 75 dB from the reference output,
a 2:24 song in 2.48 s against Demucs' own 5.05 s.

### Decision models

Tev1 4B at `/v1/systemone`: yes/no likelihoods, choices and scores in a fraction of a second, 18/18 cases identical to
llama-server to the sixth decimal in 0.68 to 0.88 of its time; 26 of 27 policy breaks caught at 0.60 s a check.

## Mosaic

A single 12 GB GPU cannot hold a chat model, a speech model, an image model and a video model at once. Mosaic shares it between
them: as many models stay resident as fit together, and a request for a model that is not resident swaps it in. The **home model**
(the `main` position's) is the one the GPU returns to: it comes back immediately after a one-off job (an image, a clip, a piece of
music) and 2 s after the GPU goes quiet following a call that is part of an agent run, so it is resident when the next message
arrives and is never reloaded between the calls of one run.

```mermaid
flowchart TD
    R(["request for model X"]) --> Q{"X resident<br/>on the GPU?"}
    Q -- yes --> A["X serves every call<br/>waiting for it"]
    Q -- no --> L["Mosaic queue<br/>speech, text, image, music, video;<br/>a call that waited two turns goes first"]
    L --> F{"room for X?"}
    F -- no --> E["a resident model steps off:<br/>idle before busy,<br/>least recently used first,<br/>the home model last"]
    E --> F
    F -- yes --> P["X placed: weights, KV cache<br/>and the working memory<br/>its next job will need"]
    P --> A
    A --> W{"GPU quiet?"}
    W -- "after a job: at once<br/>after a run's call: 2 s" --> H(["home model resident again"])
```

```mermaid
sequenceDiagram
    participant C as client
    participant M as Mosaic
    participant G as GPU (12 GB)
    Note over G: home: Qwen 4 35B-A3B resident
    C->>M: chat (main)
    M->>G: served by the home model, no load
    C->>M: image (Z-Image Turbo)
    M->>G: Qwen 4 steps off, Z-Image placed
    G-->>C: 1024×1024 image
    M->>G: job done: Z-Image steps off, Qwen 4 back
    C->>M: chat (main)
    M->>G: served at once
```

- **No refusals for lack of room**: requests queue and are served in order; a model serves every call waiting for it, then steps
  off once idle, or after another model has waited `turn_s` (60 s by default).
- **Placement is measured, never guessed**: a leaving model's memory is waited for, and the room a resident model will still
  claim at its next job is counted (FLUX.2 klein takes 3.7 GB of its 8.8 GB at its first image). A job that fails for room is
  retried once with 1 GiB more.
- **Multi-model positions**: with Mosaic on, a position can hold several models, each with its own description and tool.
- **Never during a test**: the home model is not brought back in the middle of a fit test.
- **Warm copy**: a language model stepping off keeps its worker. Its GPU buffers are CUDA VMM mappings, so their memory is released
  with every address kept: its KV cache blocks in use and its recurrent states go to RAM, its weights are refilled from the file's
  mapping on return, and its tensors, kept graphs and captured CUDA graphs are untouched. Only while RAM holds the copy beside the
  incoming model's files and work; otherwise it is unloaded as before. Measured on an RTX 3060: Qwen 4 35B-A3B (experts in RAM) back
  in 1.3 to 3.1 s instead of 41 s; Qwen3.5 9B back in 1.2 s, an image job's own time unchanged.
- Measured with Qwen3.5 9B and LTX-Video, three chats and two films at once: a chat's second answer in 2.3 s and 0.4 s, down
  from 68.6 s and 68.8 s without Mosaic.

Controls: `POST /aigearbox/mosaic` with `on`, `home`, `wait_after_jobs_s`, `wait_after_runs_s` (0 to 300 s), `turn_s` and `warm`
(on by default); `aigearbox mosaic on --home <model>`, `aigearbox mosaic wait <jobs> <runs>`, `aigearbox mosaic warm on|off`;
`serve --mosaic on` or `AIGEARBOX_MOSAIC=1`.

## Performance

Language models on an RTX 3060 12 GB (Ryzen 5 5500, 30 GB RAM, NVMe), 8-bit KV cache, tokens per second:

| Model | Prefill 8K | Decode at 8K | Prefill 32K | Decode at 32K |
|---|---|---|---|---|
| Qwen 4 35B-A3B (experts of 26 layers in RAM) | 761 | 35 | 1,009 | 36 |
| Qwen3.5 9B | 1,850 | 54 | 1,597 | 46 |
| Gemma 4 12B | 1,204 | 37 | 925 | 33 |
| SenseNova-Loop 9B | 1,015 | 33 | 884 | 27 |

NVIDIA Dory2.0 4B (Q4_K_M, 65,536 tokens read whole, then 128 written), by loops a token:

| Loops | Prefill 65K | Decode at 65K | VRAM |
|---|---|---|---|
| 2 (default) | 1,222 | 37.7 | 3.5 GiB |
| 3 | 932 | 28.5 | 4.0 GiB |
| 4 | 753 | 22.9 | 4.4 GiB |

Dory2.0 is verified against llama.cpp pull request #32766 (the commit NVIDIA's model card pins) on NVIDIA's BF16 weights: token for
token at 1, 2 and 4 loops. Its Q4_K_M and Q8_0 are made by `aigearbox quantize`, byte for byte the files `llama-quantize` writes.

Self-speculative decoding (NVIDIA's `loop_draft`: the model drafts three tokens at one loop, its own caches, and checks them at its
loops in one pass) is a load setting, `"self_speculation": true`, off by default. Measured (65,010 tokens read, then greedy):

| Loops | Prefill 65K off / on | Decode at 65K off / on | Decode at 2K off / on | Drafts accepted |
|---|---|---|---|---|
| 2 | 1,231 / 692 | 37.9 / 27.8 | 60.7 / 49.4 | 64 to 77% |
| 4 | 756 / 512 | 23.0 / 22.3 | 37.5 / 44.8 | 67 to 90% |

A model's context window is worked out, then tested: the largest the GPU holds beside the model (the KV cache's bytes per token in
the room left), at most a tenth over the window estimated to be read whole in three minutes; a read that passes three minutes is
stopped there and the next window is the tokens it read, so the fit test takes two rounds at most.

With MTP: Qwen 4 35B-A3B 48 to 57 tok/s on JSON and code, SenseNova-Loop 9B 55.7 tok/s with three drafts. Context windows found by
the fit test: Qwen 4 35B-A3B 65,536 (read whole in 65 s), Qwen3.5 9B 102,400 (read whole in 32 s), Llama 3.2 1B 131,072
(read whole in 69 s, 61 tok/s at its end).

Against llama.cpp b12826 on the same RTX 3060:

| Model | AIGearbox prefill / decode | llama-server prefill / decode |
|---|---|---|
| Qwen3.5 35B-A3B (experts in RAM) | 672 / 34.2; first token 1.6 s; 4 concurrent 36.1 | 425 / 36.6; first token 6.1 s; 4 concurrent 24.2 |
| Qwen3.5 9B | 1,816 / 58.1 | 1,802 / 56.2 |
| Gemma 4 12B | 1,059.9 / 40.14 | 1,060.2 / 38.77 |
| Gemma 4 E2B | decode 131 to 137 | decode 117 to 121 |
| Ministral 3 8B | 1,412 / 40.6 | 1,479 / 39.3 |
| Command R7B | prefill 1,900 | prefill 1,789 |
| gpt-oss 20B | decode 12 to 17 | decode 5 to 9 |

Every release image is scanned with Trivy: 0 critical, 0 high.

## Console

`aigearbox` alone opens a menu; every command has a help page (`aigearbox help <command>`).

<p align="center"><img src="docs/assets/console-menu-labs.png" alt="aigearbox menu" width="760" /></p>

The live view: each request's state, how far it has read its prompt, its decode speed and its latest tokens.

<p align="center"><img src="docs/assets/console-requests.png" alt="aigearbox requests" width="760" /></p>

Which models fit this machine, and a check of any model before it is downloaded:

<p align="center"><img src="docs/assets/console-suggest.png" alt="aigearbox suggest" width="760" /></p>
<p align="center"><img src="docs/assets/console-check.png" alt="aigearbox check" width="760" /></p>

## Install

One command installs the engine as a service on `127.0.0.1:3067` (OpenAI-compatible API at `http://127.0.0.1:3067/v1`), with an
`aigearbox` command beside it. It needs an NVIDIA graphics card with its driver, 580 or newer.

**Linux** (Docker or Podman, NVIDIA's container toolkit and the engine's image, installed as needed):

```bash
curl -fsSL https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.sh | sh
```

**Windows** (in PowerShell; WSL2 turned on, the same engine in a Linux of its own, reached from Windows at the same address):

```powershell
irm https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.ps1 | iex
```

Then:

```bash
aigearbox suggest main                                           # the models that fit this machine
aigearbox pull hf ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M
aigearbox licence accept hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M
aigearbox run hf.co/ai-laboratories/Dory2.0-4B-GGUF:Q4_K_M
```

To remove it: `curl -fsSL .../install.sh | sh -s -- --uninstall` (its models kept; `--purge` removes them too), or on Windows
`& ([scriptblock]::Create((irm https://raw.githubusercontent.com/ai-laboratories/aigearbox/main/install.ps1))) -Uninstall`.

### Docker Compose

The image is published at `ghcr.io/ai-laboratories/aigearbox` (CUDA 13, `sm_86` and `sm_89` kernels and the PyTorch families
included); it needs the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
docker compose up -d                                             # this repository's docker-compose.yml: 127.0.0.1:3067, models in a volume
docker compose exec aigearbox /opt/aigearbox/aigearbox suggest main
```

Without Compose: `docker run -d --gpus all -p 127.0.0.1:3067:3067 -v aigearbox-models:/models ghcr.io/ai-laboratories/aigearbox:latest`;
with Podman, `--device nvidia.com/gpu=all` in place of `--gpus all`.

## Quick start

```bash
build/build.sh cuda13                                          # builds in its own builder container
out/cuda13/aigearbox serve --models ~/models &
out/cuda13/aigearbox suggest main                              # the models that fit this machine
out/cuda13/aigearbox pull hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
out/cuda13/aigearbox licence accept hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
out/cuda13/aigearbox run hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
out/cuda13/aigearbox quantize model-BF16.gguf model-Q4_K_M.gguf Q4_K_M   # Q4_K_M, Q5_K_M, Q6_K, Q8_0, Q4_0 and more
```

Positions and Mosaic:

```bash
aigearbox position main  hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
aigearbox position image hf.co/leejet/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K.gguf
aigearbox position tts   hf.co/hexgrad/Kokoro-82M:kokoro-v1_0.pth
aigearbox position stt   hf.co/ggerganov/whisper.cpp:ggml-large-v3-turbo.bin
aigearbox mosaic on
```

Any OpenAI client, with a model name or a position:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:3067/v1", api_key="none")
reply = client.chat.completions.create(model="main", messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

```bash
aigearbox speak tts "The engine speaks, and then it listens to itself." -o said.wav
aigearbox hear  stt said.wav
aigearbox paint image "a lighthouse at dusk, oil painting" -o lighthouse.png
aigearbox compose music "calm piano, rain outside" --seconds 30 -o calm.wav
aigearbox film  video "a red kite over green hills" --seconds 5 -o kite.mp4
```

## Supported hardware

| | |
|---|---|
| GPU | NVIDIA, CUDA 13, driver 580 or newer; built and verified for `sm_86` (RTX 30) and `sm_89` (RTX 40); other architectures via `CMAKE_CUDA_ARCHITECTURES` |
| OS | Linux x86-64; Windows through WSL2 (the VRAM held by other processes is accounted for) |
| Memory | host RAM for mixture-of-experts offload; an NVMe drive lets experts stream from disk |
| CPU-only | not supported: every model runs on the GPU |

## API

OpenAI's endpoints (`/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/audio/transcriptions`,
`/v1/audio/translations`, `/v1/audio/speech`, `/v1/audio/voices`, `/v1/images/generations`, `/v1/models`), the generation
endpoints for music, video, lip sync, separation and decisions, and the engine's own under `/aigearbox/` (pull, check, suggest,
positions, Mosaic, the live view, licences, limitations). Every endpoint that takes a model also takes a position.
See [docs/api.md](./docs/api.md).

## Documentation

- [docs/commands.md](./docs/commands.md): every console command, its arguments and an example
- [docs/api.md](./docs/api.md): every HTTP endpoint and its fields
- [docs/how-it-works.md](./docs/how-it-works.md): workers, placement on GPU, RAM and NVMe, Mosaic, MTP, the prompt cache, the live view, the container image
- [docs/models.md](./docs/models.md): every model offered, by position, and how to bring any other by name
- [docs/limitations.md](./docs/limitations.md): what each model does and does not do well, and the engine's limits
- [docs/CHANGELOG.md](./docs/CHANGELOG.md): recent changes
- [examples/](./examples/): runnable examples with curl and Python

## License

AIGearbox is **source-available** under the [**Apache License, Version 2.0**](./LICENSE), with the **AI Laboratories
Restriction**: it may not be used, in whole or in part, in a commercial product or service that copies features of FlowFoundry
or of any other AI Laboratories product, unless AI Laboratories has agreed to it in writing (**contact@ailaboratories.ai**).

© AI Laboratories ([ailaboratories.ai](https://ailaboratories.ai)), author Vasile Alexandru Alecu. Third-party code keeps its own
licence, listed in [NOTICE](./NOTICE). Models are their makers' own, each under its own licence, which must be accepted on the
machine before the model is used (`aigearbox licences`).
