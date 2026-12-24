# Changelog

## 0.1.0 (December 2026)

- **The console made whole**: a command for every door (hear, speak, voices, paint, separate, lipsync, embed, decide, tool,
  limitations, version, unload), `aigearbox help` and a help page for every command, and a menu with the engine's
  capabilities, its models, how to use it, its limitations and its licence when it is run alone in a terminal.
- **The live view**: `GET /aigearbox/requests` and `aigearbox requests`, what each request is doing now (waiting, reading its
  prompt, writing, how fast, its last words) and each model on the card or on its way there.
- **Models by their own names, checked first**: any Hugging Face or Ollama model checked before anything is fetched, its size,
  whether it runs and where its parts go; a mixture of experts too big for the card and the memory placed with its experts
  read from an NVMe drive.
- **The thinking models offered first**: Qwen 4 35B-A3B, Qwen 3.5 9B, Gemma 4 12B and SenseNova-Loop 9B, four picks for a
  position; the room the other models hold under Mosaic counted, its memory too.
- **SenseNova-Loop 9B**: Qwen 3.5's layers looped with mHC streams, its fused mHC operations bit-exact with the step by step
  ones, its picture part.
- **MTP guesses** in the server: Qwen 3.5's and SenseNova-Loop's own layer, and Qwen 4's from its own file, up to three
  guesses checked in one pass, rolled back with nothing read again; a model with its experts in memory leaves its MTP layer
  for the rest of a request when too few guesses stand.
- **Licences**: a model whose licence is not accepted is never loaded, at the engine's start nor brought back by Mosaic, and
  is let go without its licence.
- **The prompt cache in memory** sized by what the machine has free beyond the model's own part.
