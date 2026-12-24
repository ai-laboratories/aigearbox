<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/ai-laboratories-logo-white.png" />
    <img src="docs/assets/ai-laboratories-logo-black.png" alt="AI Laboratories" height="96" />
  </picture>
  <img src="docs/assets/divider.svg" alt="" height="96" />
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/flowfoundry-logo-thin-white.svg" />
    <img src="docs/assets/flowfoundry-logo-thin-black.svg" alt="FlowFoundry" height="96" />
  </picture>
</p>

<h1 align="center">AIGearbox</h1>

<p align="center"><strong>Your own AI models on your own graphics card: thinking, pictures, voices, music and video, from one engine.</strong></p>

<p align="center">
  <a href="./LICENSE"><img alt="license" src="https://img.shields.io/badge/license-Apache%202.0%20%2B%20AI%20Laboratories%20Restriction-818cf8.svg" /></a>
  <img alt="NVIDIA CUDA 13" src="https://img.shields.io/badge/NVIDIA-CUDA%2013-76b900.svg" />
  <img alt="written in C" src="https://img.shields.io/badge/written%20in-C%20on%20ggml-3b82f6.svg" />
  <img alt="OpenAI compatible" src="https://img.shields.io/badge/OpenAI-compatible-c084fc.svg" />
</p>

**AIGearbox** is an engine that runs **your own AI models on your own computer**,
on its NVIDIA graphics card, with nothing sent anywhere. One engine serves every
kind of model at once, each in a worker of its own:

- **thinking and writing**: chat models that reason, call tools and read
  pictures themselves (Qwen 4, Qwen 3.5, Gemma 4, SenseNova-Loop, Llama,
  Gemma 3, GLM, Granite, gpt-oss, DeepSeek and many more), fetched from
  **Hugging Face** or **Ollama's library** by their own names;
- **hearing, speaking, pictures, music and video**: Whisper and Parakeet,
  Kokoro and voices made from your own recordings, Z-Image and FLUX.2,
  ACE-Step, Wan 2.2 and LTX-Video, lip sync, a song's parts separated, and
  embeddings for search;
- **positions**: one model for each kind of work (main, internal, vision,
  classifier, speech, image, video, music and your own), each a tool your
  programs and agents can call by its position;
- **Mosaic**: every position on one graphics card, models swapping in as they
  are asked for, the thinking model coming back after;
- **large mixtures of experts on small cards**: the experts kept in the
  computer's memory, or read from an NVMe drive, the other layers on the card;
- **MTP guesses**: a model's own next-word guesses checked in one pass, for
  more words a second (Qwen 4: 48 to 57 a second on structured answers on a
  12 GB card, against 38 to 40 without);
- **checks before fetching**: whether a model fits this computer, where its
  parts go and how fast it writes, before a byte is downloaded;
- **the live view**: what each request is doing now, how far it has read, how
  fast it writes and its last words;
- **OpenAI's doors**, so programs and libraries made for OpenAI work with it as
  they are, and a **console** with a menu, a help page for every command and a
  built-in agent.

It is AI Laboratories' own engine, written in C on ggml, every model family in
it ported and checked word for word against the engine it ran in before. It
powers the compute devices of **FlowFoundry**, where each person's own models
answer their agents.

> **License at a glance:** the source is public and you may use it under the
> [Apache License 2.0](./LICENSE), with one restriction: it may not be used in a
> commercial product or service that copies features of FlowFoundry or of any
> other AI Laboratories product, unless AI Laboratories agrees to it in writing
> (contact@ailaboratories.ai). See [License](#license) below.

## Get started

```bash
build/build.sh cuda13                      # the engine, built in its own builder container
out/cuda13/aigearbox serve --models ~/models &
out/cuda13/aigearbox suggest main          # the models that fit this computer, the most capable first
out/cuda13/aigearbox pull hf ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
out/cuda13/aigearbox licence accept hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
out/cuda13/aigearbox run hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
```

Run `aigearbox` alone in a terminal for its menu: the models on this computer,
pulling one, a chat, what the engine is doing now, its positions, what it can
do, the models it offers, how to use it, its limitations and its licence.
`aigearbox help` lists every command and `aigearbox help <command>` explains one.

### Use it from any program made for OpenAI

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"model": "main", "messages": [{"role": "user", "content": "Hello"}]}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(model="main", messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

A request may name a model, or a position (`main`, `image`, `tts`...) and the
model that holds it answers.

### Give each kind of work its model

```bash
aigearbox position main  hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M
aigearbox position image hf.co/leejet/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K.gguf
aigearbox position tts   hf.co/hexgrad/Kokoro-82M:kokoro-v1_0.pth
aigearbox position stt   hf.co/ggerganov/whisper.cpp:ggml-large-v3-turbo.bin
aigearbox mosaic on      # every position on one card, swapping in as asked
```

### Make things

```bash
aigearbox speak tts "Good morning, here is your day." -o morning.wav
aigearbox hear stt morning.wav
aigearbox paint image "a lighthouse at dusk, oil painting" -o lighthouse.png
aigearbox compose music "calm piano, rain outside" --seconds 30 -o calm.wav
aigearbox film video "a red kite over green hills" --seconds 5 -o kite.mp4
```

### Speed on a 12 GB card

Measured on an NVIDIA RTX 3060 (12 GB) with a Ryzen 5 5500 and 30 GB of memory,
the cache of the conversation at 8 bits (the default), tokens a second:

| Model | Reads 8K | Writes at 8K | Reads 32K | Writes at 32K |
|---|---|---|---|---|
| Qwen 3.5 9B | 1,850 | 54 | 1,597 | 46 |
| Gemma 4 12B | 1,204 | 37 | 925 | 33 |
| SenseNova-Loop 9B | 1,015 | 33 | 884 | 27 |
| Qwen 4 35B-A3B (experts in memory) | 761 | 35 | 1,009 | 36 |

Qwen 4 35B-A3B keeps 9.0 GB on the card and the experts of 26 of its layers (11.5 GB) in the computer's memory. With its MTP
guesses it writes 48 to 57 tokens a second on structured answers (JSON, code), against 38 to 40 without.

## Requirements

- **Linux** on x86-64 (the device image is Ubuntu 24.04).
- An **NVIDIA graphics card** with a driver of 580 or newer (CUDA 13). The
  default build targets the RTX 30 series (`sm_86`); set
  `CMAKE_CUDA_ARCHITECTURES` in `build/build.sh` for another card. AIGearbox
  never runs a model on the processor alone.
- Memory and disk for the models you run; an **NVMe drive** lets large
  mixtures of experts read their experts from it.
- **podman** (or docker) for the builder container.

## Build

```bash
build/build.sh cpu|cuda13|cuda12           # the engine into out/<variant>
build/build.sh image-cuda13                # the engine for the device image, every CPU level and the PyTorch families
```

The device image, a container with the engine, its CUDA and PyTorch libraries
and FFmpeg, is built from [image/Containerfile](./image/Containerfile) over the
`image-cuda13` build (see [docs/how-it-works.md](./docs/how-it-works.md#the-device-image)).
The `tests/` folder holds the engine's own checks.

## Documentation & examples

- [docs/commands.md](./docs/commands.md): **every command** of the console, its arguments and an example.
- [docs/api.md](./docs/api.md): **the HTTP doors**, OpenAI's and the engine's own, with what each takes.
- [docs/how-it-works.md](./docs/how-it-works.md): positions, workers, placement on the card, memory and NVMe, Mosaic, MTP guesses, the prompt cache, the live view.
- [docs/models.md](./docs/models.md): **the models AIGearbox offers**, by position, and how to bring any other by its name.
- [docs/limitations.md](./docs/limitations.md): what each model can do and what it is not good at, and the engine's own limits.
- [docs/CHANGELOG.md](./docs/CHANGELOG.md): recent engine work.
- [examples/](./examples/): runnable examples with curl and Python.

## License

AIGearbox is **source-available** under the [**Apache License, Version 2.0**](./LICENSE),
with the **AI Laboratories Restriction**. © AI Laboratories, author
Vasile Alexandru Alecu ([ailaboratories.ai](https://ailaboratories.ai)).

You may read, download, modify and use it under the Apache License 2.0. **You
may not use it, in whole or in part, in a commercial product or service that
copies features of FlowFoundry or of any other AI Laboratories product**,
unless AI Laboratories has agreed to it in writing: write to
**contact@ailaboratories.ai**.

The work of others it carries keeps its own licence, listed in [NOTICE](./NOTICE).
The models it fetches are their makers' own, each under its own licence:
`aigearbox licences` shows each whole, and a model is used only once its licence
is accepted on that computer.
