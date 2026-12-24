# Commands

Every command of `aigearbox`, as `aigearbox help <command>` prints it. The commands that talk to a model ask the server at
`AIGEARBOX_HOST`, else `http://127.0.0.1:3067` (start one with `aigearbox serve`).

## Talk to a model

### `run`

```
aigearbox run <model> [prompt] [--ctx N] [--placement card|memory|nvme] [--think on|off] [--verbose]
```

Ask a model on the server one question, or talk with it in a conversation when no prompt is given (/bye ends it, /? lists its own commands).
Example: `aigearbox run hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M "Write a haiku about rivers"`

### `chat`

```
aigearbox chat <model.gguf | name --models DIR> [--ctx N] [--placement card|memory|nvme] [--think on|off] [--temp T] [--system TEXT] [--max WORDS]
```

Talk with a model loaded right here in the console, with no server.
Example: `aigearbox chat ./Qwen3.5-9B-Q4_K_M.gguf --ctx 8192`

### `agent`

```
aigearbox agent [--b64]
```

The built-in agent: the main position's model leads and every other position's model is one of its tools (/hear <file> says a recording to it).
Example: `aigearbox agent`

### `requests`

```
aigearbox requests
```

What each request is doing now: waiting, reading its prompt (how far), or writing (how many words, how fast, its last words), and each model on the card or on its way there.
Example: `aigearbox requests`

## Models on this computer

### `list`

```
aigearbox list
```

Every model on this computer, its size and when it was changed (ls is the same).
Example: `aigearbox list`

### `ps`

```
aigearbox ps
```

The models loaded now, where (card or memory) and how much of the card each holds.
Example: `aigearbox ps`

### `pull`

```
aigearbox pull ollama <name[:tag]> | hf <maker>/<repo>[:<quant> | /<file.gguf>]
```

Fetch a model from Ollama's library or from Hugging Face, with its picture part and its other parts beside it.
Example: `aigearbox pull hf unsloth/gemma-4-12b-it-GGUF:Q4_K_M`

### `show`

```
aigearbox show <model> [--modelfile | --parameters | --template | --system | --license]
```

A model's details: its family, size, context, template, settings and licence.
Example: `aigearbox show qwen3.5:9b --license`

### `load`

```
aigearbox load <model> [--ctx N] [--slots N] [--placement card|memory|nvme] [--card N] [--cards N,M]
```

Load a model now with the settings given, so its first answer does not wait.
Example: `aigearbox load qwen3.5:9b --ctx 32768`

### `stop`

```
aigearbox stop <model>
```

Let a model go from the card and the memory (unload is the same).
Example: `aigearbox stop qwen3.5:9b`

### `rm`

```
aigearbox rm <model>...
```

Delete models from this computer.
Example: `aigearbox rm llama3.2:1b`

### `cp`

```
aigearbox cp <model> <new name>
```

Copy a model under a new name (its files are shared, not copied).
Example: `aigearbox cp qwen3.5:9b my-assistant`

### `create`

```
aigearbox create <new> --from <model> [key=value ...] | <new> -f <Modelfile>
```

Make a model of your own from another, with its own settings, instructions or template.
Example: `aigearbox create helper --from qwen3.5:9b temperature=0.3`

### `card`

```
aigearbox card <model> [set key=value ... | unset key ... | reset]
```

A model's card: the settings it is loaded and answers with (context, cache bits, sampling, instructions).
Example: `aigearbox card qwen3.5:9b set context_size=65536`

### `test`

```
aigearbox test <model> [load settings] [--own]
```

Find the largest conversation this computer holds for a model, reading it whole and writing at its end, and keep it as its card.
Example: `aigearbox test hf.co/sensenova/SenseNova-Loop-9B-GGUF:Q4_K_M`

### `licences`

```
aigearbox licences | licence accept|refuse <model>
```

Every model's licence whole; a model is used only once its licence is accepted on this computer.
Example: `aigearbox licence accept qwen3.5:9b`

### `limitations`

```
aigearbox limitations [model]
```

What each model on this computer can do, and what it is not good at.
Example: `aigearbox limitations`

## Positions, tools and Mosaic

### `positions`

```
aigearbox positions | position <position> <model> [--add] | position <p> --clear | position <p> [<model>] --drop
```

The engine's positions (main, internal, vision, classifier, stt, tts, image, video, music, lipsync, and your own) and the model each holds; a request may name a position instead of a model.
Example: `aigearbox position main hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M`

### `tools`

```
aigearbox tools
```

Every tool the engine writes from a position's model, and what each takes.
Example: `aigearbox tools`

### `tool`

```
aigearbox tool <position> [key=value ...] [--model M] [-o DIR]
```

Run a position's tool with its arguments; the files it makes are written into DIR.
Example: `aigearbox tool image prompt="a lighthouse at dawn"`

### `mosaic`

```
aigearbox mosaic | mosaic on [--home <model>] | mosaic off | mosaic wait <after jobs s> <after runs s> | mosaic warm on|off
```

Mosaic (experimental): every position on one card, as many models loaded as fit and the rest swapping in when asked; the thinking model comes back after. A thinking model stepping off is kept warm, its card part in the computer's memory, while the memory holds it beside the working model (warm off: unloaded).
Example: `aigearbox mosaic on`

## Make things

### `hear`

```
aigearbox hear <model> <recording> [--translate] [--language L] [--format json|text|srt|vtt|verbose_json]
```

Write a recording as words; --translate writes it in English.
Example: `aigearbox hear whisper-large-v3-turbo meeting.m4a --format srt`

### `speak`

```
aigearbox speak <model> <words> [--voice V] [--speed S] [--language L] [--format wav|mp3|opus|aac|flac|pcm] [-o FILE]
```

Say the words aloud as a sound file.
Example: `aigearbox speak kokoro "Good morning" --voice af_heart -o hello.wav`

### `voices`

```
aigearbox voices <model> | <model> make <name> <recording> "<what it says>" | <model> rm <name>
```

A speaking model's own voices, made from your recordings; speak says one with --voice.
Example: `aigearbox voices omnivoice make grandpa grandpa.wav "Hello, it is me."`

### `paint`

```
aigearbox paint <model> <words> [--size WxH] [--seed S] [--steps N] [--picture FILE]... [-o FILE]
```

Make a picture from the words, or from a picture of yours, as a PNG.
Example: `aigearbox paint z-image-turbo "a red fox in snow" --size 1024x1024`

### `compose`

```
aigearbox compose <model> <words> [--seconds N] [--seed S] [--lyrics TEXT] [--audio FILE [--rework | --redo FROM TO | --add PARTS | --pull-out PART]] [-o FILE]
```

Make music from the words as a WAV, or continue, rework, redo or add to a piece of yours.
Example: `aigearbox compose acestep "calm piano, rain" --seconds 60`

### `film`

```
aigearbox film <model> <words> [--picture FILE[@SECOND]]... [--seconds N] [--width W] [--height H] [--seed S] [-o FILE]
```

Make a short film from the words, or starting from your pictures, as an MP4.
Example: `aigearbox film ltx "waves at sunset" --seconds 5`

### `separate`

```
aigearbox separate <model> <song> [--parts vocals,drums,bass,other,guitar,piano] [--remove] [-o DIR]
```

Take a song's parts out alone, or give the song without them (--remove), as WAV files.
Example: `aigearbox separate demucs song.mp3 --parts vocals --remove`

### `lipsync`

```
aigearbox lipsync <model> <film> <voice> [--face left|right] [--steps N] [--seed S] [-o FILE]
```

Make the speaker in a shot say a new line, their lips moving with it, as an MP4.
Example: `aigearbox lipsync latentsync shot.mp4 line.wav`

### `embed`

```
aigearbox embed <model> <text> [--json]
```

A text's vector for search and comparison: its size and first numbers, or all of it.
Example: `aigearbox embed embeddinggemma "the quick brown fox"`

### `decide`

```
aigearbox decide <model> "<what is known>" "<a yes or no question>" | <model> --file <request.json>
```

Ask the Decision Model: how likely the answer is yes, or a whole request of choices and scores.
Example: `aigearbox decide tev1:4b "The user asked for a picture" "Is a picture model needed?"`

## Size a model for this computer (no server needed)

### `cards`

```
aigearbox cards [--json]
```

This computer's graphics cards, their memory, their speed and what is free now.
Example: `aigearbox cards`

### `suggest`

```
aigearbox suggest <position> [--json]
```

The models that fit this computer for a position, the most capable first, with how much of the card each takes and how fast it writes.
Example: `aigearbox suggest main`

### `check`

```
aigearbox check <model.gguf | name --models DIR | name --from ollama|hf> [--placement card|memory|nvme] [--ctx N] [--slots N] [--card N] [--json]
```

Whether a model fits this computer before anything is fetched: its size, where its parts go (card, memory, NVMe drive) and what is left.
Example: `aigearbox check hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M --from hf`

### `options`

```
aigearbox options <model.gguf | name --models DIR> [--ctx N] [--slots N] [--json]
```

Every way a model can be placed here, and the largest conversation each holds.
Example: `aigearbox options ./model.gguf`

### `settings`

```
aigearbox settings <model.gguf | name --models DIR | name --from ollama|hf> [--json]
```

The settings the engine would give a model on this computer.
Example: `aigearbox settings qwen3.5:9b --from ollama`

## Run the engine

### `serve`

```
aigearbox serve [<model.gguf>] [--models DIR] [--placement card|memory|nvme] [--ctx N] [--slots N] [--threads N] [--card N] [--host ADDR] [--port N] [--mosaic on|off] [--mosaic-home <model>] [--outputs DIR]
```

Start the server: OpenAI's doors (/v1/chat/completions, /v1/embeddings, /v1/audio, /v1/images) and the engine's own (/aigearbox), on port 3067.
Example: `aigearbox serve --models ~/models --port 3067`

### `version`

```
aigearbox version
```

The server's version and where it answers.
Example: `aigearbox version`

## About

### `help`

```
aigearbox help [command]
```

Every command, or one command's arguments, what it does and an example.
Example: `aigearbox help pull`

### `about`

```
aigearbox about [capabilities | models | use | limitations | licence]
```

The engine, its author and its licence; or one page: what it can do, the models it offers, how to use it, its limitations, its licence.
Example: `aigearbox about models`

