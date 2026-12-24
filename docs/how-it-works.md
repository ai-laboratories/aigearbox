# How AIGearbox works

## One server, a worker for each model

`aigearbox serve` is one program. It keeps the models folder (each model's files, its manifest, its card of settings and its
licence), answers the HTTP doors, and starts **a worker process for each model it loads**. A worker holds its model on the graphics
card and runs its requests; the server hands it each request's tokens and reads back each word as it is written, so one model
failing never takes another down, and a worker is started again when its model is asked for again.

Text models run on **ggml**, each family (Qwen 3.5 and Qwen 4, Gemma 3 and 4, Llama 3 and 4, SenseNova-Loop, GLM, Granite,
gpt-oss, DeepSeek, Nemotron and the others) written in C as its own graph, its tokenizer, chat template and the reader of its words
(thinking, content and tool calls) ported and checked word for word against the engine it ran in before. Hearing, speaking,
pictures, music, video, lip sync and separating run on ggml or, for the families compiled for each card, on PyTorch's libraries.

## Positions

A **position** is a kind of work: `main` (the thinking model), `internal`, `vision`, `classifier` (the Decision Model), `stt`,
`tts`, `image`, `video`, `music`, `lipsync`, and positions of your own. Each holds a model; a request may name the position, and
`aigearbox tools` lists the tool each position's model gives an agent. One model may hold two positions, loaded once.

## Placement: the card, the memory, the NVMe drive

Before a model is loaded, the engine works out where each of its parts goes:

- **card**: everything on the graphics card, the fastest;
- **memory**: the card holds what it can and the experts of a mixture of experts (Qwen 4, Qwen 3.5 35B-A3B, gpt-oss and others)
  stay in the computer's memory, the processor working them, the first layers' experts there first;
- **NVMe**: the experts read straight from the model's file on an NVMe drive as they are needed, for a model the card and the
  memory cannot hold together.

A model's **context** (how much of a conversation it keeps in mind) and its **cache** (8 bits, the default, or 16 exact) are part of
the same sum. `aigearbox check` and `aigearbox suggest` do it before anything is fetched, reading only the model's header from
Hugging Face or Ollama; `aigearbox test` finds the largest conversation a model holds on this computer, reading it whole and writing
at its end, and keeps it as the model's card.

## Mosaic

With **Mosaic** on, every position shares one graphics card: as many models stay loaded as fit together, and a call for one that is
not loaded swaps it in, the one used longest ago stepping off. The thinking model (the `main` position's) is the **home**: it comes
back onto the card a moment after another model's call ends, so it is there when the person speaks again. Calls wait their turn
while a swap happens.

## MTP guesses

Models that carry an **MTP layer** (multi-token prediction: Qwen 3.5's and SenseNova-Loop's in their own file, Qwen 4's in a file
of its own beside it) guess the next words while each word is written. The next pass checks the guesses with the word itself, and
every guess that stands is a word written for free; one that does not is rolled back with nothing read again. On structured answers
(JSON, code) most guesses stand. A model with its experts in memory leaves its MTP layer for the rest of a request when too few
guesses stand, so it is never slower for it.

## The prompt cache

A conversation's state is kept between its turns: in its slot while it is loaded, and in the computer's memory (up to 8 GB, or what
the machine has free) when another conversation takes the slot, so a long conversation's next turn reads only its new words. For
models whose state cannot be cut back (delta networks), checkpoints are kept along the conversation.

## The live view

`GET /aigearbox/requests` (`aigearbox requests`) shows each request as it runs: waiting, reading its prompt (how far of how much,
as its worker says after each pass), or writing (how many words, how fast, its last words), and each model on the card, being
placed, or waiting for it.

## Licences

Each model's licence is read from its files and its makers' pages. A model is used only once its licence is accepted on the computer
(`aigearbox licences`, `aigearbox licence accept <model>`); until then it is never loaded, even at the engine's start.

## The device image

`build/build.sh image-cuda13` builds the engine with every CPU level ggml offers and the PyTorch families' programs compiled for each
card architecture (this step needs a graphics card), into `out/image-cuda13`. [image/Containerfile](../image/Containerfile) then
makes the image from it: Ubuntu 24.04, the engine in `/opt/aigearbox` with its `LICENSE` and `NOTICE`, NVIDIA's CUDA 13 runtime,
cuBLAS and NCCL, PyTorch 2.7.1's libraries with NVIDIA's CUDA 12.6 ones, and FFmpeg as its own program. Its build context is the
`image-cuda13` build and PyTorch's libraries as pip lays them out (`torch/`, `nvidia/`, `cusparselt/`). Run it with the card and a
models folder:

```bash
podman run --device nvidia.com/gpu=all -p 127.0.0.1:8080:8080 -v ~/models:/models <image>
```
