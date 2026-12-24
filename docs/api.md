# The HTTP doors

`aigearbox serve` answers on port 3067 (`--port` changes it). Wherever a door takes a `model`, it also takes a **position**
(`main`, `internal`, `vision`, `classifier`, `stt`, `tts`, `image`, `video`, `music`, `lipsync` or one of your own) and the
model that holds it answers. A model is used only once its licence is accepted on the computer.

## OpenAI's doors

Programs and libraries made for OpenAI work with these as they are (`base_url = http://<host>:3067/v1`).

| Door | Method | What it does |
|---|---|---|
| `/v1/chat/completions` | POST | A conversation's next message: tools and `tool_choice`, `response_format` and JSON schemas, pictures in the messages, streaming, `chat_template_kwargs` (for example `{"enable_thinking": false}`) |
| `/v1/completions` | POST | A text continued from a raw prompt, streaming too |
| `/v1/embeddings` | POST | A text's vector (a picture's too, for a model that reads pictures) |
| `/v1/audio/transcriptions` | POST | A recording written as words (multipart `file`, `model`, `language`, `response_format`: json, text, srt, vtt, verbose_json) |
| `/v1/audio/translations` | POST | A recording written in English |
| `/v1/audio/speech` | POST | Words said aloud (`model`, `input`, `voice`, `speed`, `response_format`: wav, mp3, opus, aac, flac, pcm) |
| `/v1/audio/voices` | GET, POST, DELETE | A speaking model's own voices, made from your recordings |
| `/v1/images/generations` | POST | A picture made from words, or from pictures of yours (`size`, `seed`, `images`) |
| `/v1/models` | GET | Every model on the computer, its size, and while it is loaded its context and card |

Setting `keep_alive` to 0 on a request that asks nothing lets that model go from the card.

## Music, film, lip sync, separating, deciding

| Door | Method | What it does |
|---|---|---|
| `/v1/sound-generation` | POST | Music from words and lyrics, or a piece of yours continued, reworked, redone or added to |
| `/video` | POST | A short film from words, or starting from your pictures, as an MP4 |
| `/v1/video/lip-sync` | POST | A speaker in a shot made to say a new line |
| `/v1/audio/separate` | POST | A song's parts taken out alone, or the song without them |
| `/v1/systemone` | POST | The Decision Model: a yes or no likelihood, a choice or a score, for questions about what is known |

## The engine's own doors

| Door | Method | What it does |
|---|---|---|
| `/aigearbox/pull` | POST | Fetch a model from Hugging Face or Ollama's library, with its picture part and its other parts, streaming its progress |
| `/aigearbox/copy`, `/aigearbox/create` | POST | A model under a new name, or one of your own made from another with its own settings |
| `/aigearbox/card` | POST, DELETE | A model's card: the settings it is loaded and answers with |
| `/aigearbox/load` | POST | Load a model now with the settings given (`context_size`, `cache_bits` 8 or 16, `loops` and `self_speculation` for a looped model, `slots`, `placement` card, memory or nvme) |
| `/aigearbox/test` | POST | Find the largest conversation this computer holds for a model, reading it whole and writing at its end, kept as its card |
| `/aigearbox/check` | POST | Whether a model fits this computer before anything is fetched (`model`, `from`: hf or ollama, `placement`) |
| `/aigearbox/suggest` | POST | The models that fit this computer for a position, the most capable first |
| `/aigearbox/options`, `/aigearbox/settings` | POST | Every way a model can be placed here, and the settings the engine would give it |
| `/aigearbox/cards` | GET | This computer's graphics cards, their memory and speed |
| `/aigearbox/positions` | GET | Every position and the model each holds |
| `/aigearbox/position` | POST | Give a position its model, add a further one (Mosaic on), or clear it |
| `/aigearbox/tools` | GET | Every tool the engine writes from a position's model |
| `/aigearbox/run/<position>` | POST | Run a position's tool with its arguments |
| `/aigearbox/mosaic` | GET, POST | Mosaic on or off, its home model, how long it waits before the home model comes back, its warm copy (`warm`, on by default; `kept_warm` lists the models kept warm and the memory each holds) |
| `/aigearbox/requests` | GET | What each request is doing now: waiting, reading its prompt (how far), writing (how many, how fast, its last words), and each model on the card or on its way there |
| `/aigearbox/licences` | GET | Every model's licence whole, and whether it is accepted on this computer |
| `/aigearbox/licence` | POST | Accept or refuse a model's licence |
| `/aigearbox/limitations` | GET | What each model can do and what it is not good at |
| `/aigearbox/version` | GET | The engine's version |
| `/readyz`, `/healthz` | GET | Answered as soon as the server is up |
