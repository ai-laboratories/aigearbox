# Models

The models AIGearbox offers, by position, the most capable first, as `aigearbox about models` prints them.
`aigearbox suggest <position>` says which of them fit a computer, with how much of its card each takes and how fast it writes.

Any other model may be brought **by its own name**: Hugging Face's `hf.co/<maker>/<repo>:<quant>` (a GGUF repository) or
Ollama's `name:tag`. `aigearbox check <name>` says before anything is fetched whether AIGearbox runs it and whether it fits;
`aigearbox pull` fetches it with its picture part and its other parts beside it.


## Thinking (the main position)

| Model | Its name |
|---|---|
| Qwen4 35B-A3B | `hf.co/ggml-org/Qwen4-35B-A3B-GGUF:Q4_K_M` |
| Qwen3.5 9B | `hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M` |
| Gemma 4 12B | `hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M` |
| SenseNova-Loop 9B | `hf.co/sensenova/SenseNova-Loop-9B-GGUF:Q4_K_M` |
| Qwen3.5 122B-A10B | `qwen3.5:122b-a10b` |
| Llama 4 Scout 17B-16E | `llama4:scout` |
| Llama 4 Maverick 17B-128E | `llama4:maverick` |
| Llama 3.3 70B | `llama3.3:70b` |
| Llama 3.1 8B | `llama3.1:8b` |
| Llama 3.2 3B | `llama3.2:3b` |
| Llama 3.2 1B | `llama3.2:1b` |
| Gemma 3 27B | `hf.co/ggml-org/gemma-3-27b-it-GGUF:Q4_K_M` |
| Gemma 3 12B | `hf.co/ggml-org/gemma-3-12b-it-GGUF:Q4_K_M` |
| Gemma 3 4B | `hf.co/ggml-org/gemma-3-4b-it-GGUF:Q4_K_M` |
| LLaVA 7B | `llava:7b` |
| LLaVA-Llama3 8B | `llava-llama3:8b` |
| LLaVA-Phi3 3.8B | `llava-phi3:3.8b` |
| Moondream 2 1.8B | `moondream:1.8b` |
| Granite 3.2 Vision 2B | `granite3.2-vision:2b` |
| MiniCPM-V 2.6 8B | `minicpm-v:8b` |
| Gemma 3 1B | `hf.co/ggml-org/gemma-3-1b-it-GGUF:Q4_K_M` |
| GLM-4 9B Chat | `hf.co/bartowski/glm-4-9b-chat-GGUF:Q4_K_M` |
| CodeGeeX4 9B | `hf.co/bartowski/codegeex4-all-9b-GGUF:Q4_K_M` |
| Gemma 3n E4B | `gemma3n:e4b` |
| Gemma 3n E2B | `gemma3n:e2b` |
| Qwen2.5-VL 72B | `hf.co/ggml-org/Qwen2.5-VL-72B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 32B | `hf.co/ggml-org/Qwen2.5-VL-32B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 7B | `hf.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 3B | `hf.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF:Q4_K_M` |
| Gemma 2 2B | `hf.co/bartowski/gemma-2-2b-it-GGUF:Q4_K_M` |
| Qwen3 30B-A3B | `hf.co/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF:Q4_K_M` |
| Qwen3-Coder 30B-A3B | `hf.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF:Q4_K_M` |
| Qwen3-Coder-Next 80B-A3B | `qwen3-coder-next:latest` |
| Qwen3 14B | `hf.co/Qwen/Qwen3-14B-GGUF:Q4_K_M` |
| Qwen3 8B | `hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M` |
| Qwen3 4B | `hf.co/Qwen/Qwen3-4B-GGUF:Q4_K_M` |
| Qwen2.5 7B | `hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5 Coder 7B | `hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5 3B | `hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M` |
| Phi-4 14B | `hf.co/bartowski/phi-4-GGUF:Q4_K_M` |
| Phi-4 mini 3.8B | `hf.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF:Q4_K_M` |
| Phi-3.5 mini 3.8B | `hf.co/bartowski/Phi-3.5-mini-instruct-GGUF:Q4_K_M` |
| Granite 3.3 8B | `hf.co/ibm-granite/granite-3.3-8b-instruct-GGUF:Q4_K_M` |
| Granite 3.3 2B | `hf.co/ibm-granite/granite-3.3-2b-instruct-GGUF:Q4_K_M` |
| Granite 4.0 micro 3B | `hf.co/ibm-granite/granite-4.0-micro-GGUF:Q4_K_M` |
| Granite 3.1 MoE 3B | `hf.co/bartowski/granite-3.1-3b-a800m-instruct-GGUF:Q4_K_M` |
| Granite 4.0 H Tiny 7B | `hf.co/ibm-granite/granite-4.0-h-tiny-GGUF:Q4_K_M` |
| Granite 4.0 H Micro 3B | `hf.co/ibm-granite/granite-4.0-h-micro-GGUF:Q4_K_M` |
| gpt-oss 20B | `hf.co/ggml-org/gpt-oss-20b-GGUF:MXFP4` |
| gpt-oss 120B | `hf.co/ggml-org/gpt-oss-120b-GGUF:MXFP4` |
| Ministral 3 14B | `hf.co/mistralai/Ministral-3-14B-Instruct-2512-GGUF:Q4_K_M` |
| Ministral 3 8B | `hf.co/mistralai/Ministral-3-8B-Instruct-2512-GGUF:Q4_K_M` |
| Ministral 3 3B | `hf.co/mistralai/Ministral-3-3B-Instruct-2512-GGUF:Q4_K_M` |
| Phi-2 | `phi:2.7b` |
| LFM2.5 1.2B Thinking | `hf.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF:Q4_K_M` |
| LFM2.5 1.2B Instruct | `hf.co/LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M` |
| LFM2 2.6B | `hf.co/LiquidAI/LFM2-2.6B-GGUF:Q4_K_M` |
| LFM2 1.2B | `hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M` |
| LFM2.5-VL 1.6B | `hf.co/LiquidAI/LFM2.5-VL-1.6B-GGUF:Q8_0` |
| LFM3-Omni 1.7B | `lfm3-omni:latest` |
| LFM2 700M | `hf.co/LiquidAI/LFM2-700M-GGUF:Q4_K_M` |
| LFM2 350M | `hf.co/LiquidAI/LFM2-350M-GGUF:Q4_K_M` |
| InternLM2 20B | `internlm2:20b` |
| InternLM2 7B | `internlm2:7b` |
| InternLM2 1.8B | `internlm2:1.8b` |
| Falcon 180B | `falcon:180b` |
| Falcon 40B | `falcon:40b` |
| Falcon 7B | `falcon:7b` |
| Falcon 2 11B | `falcon2:11b` |
| StableLM 2 12B | `stablelm2:12b` |
| StableLM 2 1.6B | `stablelm2:1.6b` |
| Stable Code 3B | `stable-code:3b` |
| StableLM Zephyr 3B | `stablelm-zephyr:3b` |
| Code Llama 70B | `codellama:70b` |
| Code Llama 34B | `codellama:34b` |
| Code Llama 13B | `codellama:13b` |
| Code Llama 7B | `codellama:7b` |
| StarCoder 15B | `starcoder:15b` |
| StarCoder 7B | `starcoder:7b` |
| StarCoder 3B | `starcoder:3b` |
| StarCoder 1B | `starcoder:1b` |
| WizardLM 2 8x22B | `wizardlm2:8x22b` |
| WizardLM 2 7B | `wizardlm2:7b` |
| Vicuna 13B | `vicuna:13b` |
| Vicuna 7B | `vicuna:7b` |
| Orca Mini 13B | `orca-mini:13b` |
| Orca Mini 7B | `orca-mini:7b` |
| Orca Mini 3B | `orca-mini:3b` |
| Mixtral 8x22B | `mixtral:8x22b` |
| Mixtral 8x7B | `mixtral:8x7b` |
| Mistral 7B | `mistral:7b` |
| Mistral Nemo 12B | `hf.co/bartowski/Mistral-Nemo-Instruct-2407-GGUF:Q4_K_M` |
| Mistral Small 3.2 24B | `hf.co/bartowski/mistralai_Mistral-Small-3.2-24B-Instruct-2506-GGUF:Q4_K_M` |
| OLMo 3 7B Think | `olmo-3:7b-think` |
| OLMo 3 7B Instruct | `olmo-3:7b-instruct` |
| OLMo 3 32B Think | `olmo-3:32b-think` |
| OLMo 3.1 32B Think | `olmo-3.1:32b-think` |
| OLMo 3.1 32B Instruct | `olmo-3.1:32b-instruct` |
| LFM2.5 8B-A1B | `lfm2.5:8b` |
| LFM2.5 24B-A2B | `lfm2.5:24b` |
| LFM2 24B-A2B | `lfm2:24b` |
| Nemotron 3 Nano 4B | `nemotron-3-nano:4b` |
| Nemotron 3 Nano 30B-A3B | `nemotron-3-nano:30b` |
| Nemotron 3 Omni 33B-A3B | `nemotron3:latest` |
| Nemotron Cascade 2 30B-A3B | `nemotron-cascade-2:30b` |
| Nemotron 3.5 Lightning 30B-A3B nemotron-3.5-lightning:30b | |
| Nemotron 3 Super 120B-A12B | `nemotron-3-super:120b` |
| Nemotron 3.5 Super 120B-A12B nemotron-3.5-super:120b | |
| Nemotron 3.5 Bolt 74B-A9B | `nemotron-3.5-bolt:74b-a9b` |
| OLMo 2 13B | `hf.co/allenai/OLMo-2-1124-13B-Instruct-GGUF:Q4_K_M` |
| OLMo 2 7B | `hf.co/allenai/OLMo-2-1124-7B-Instruct-GGUF:Q4_K_M` |
| OLMo 2 1B | `hf.co/allenai/OLMo-2-0425-1B-Instruct-GGUF:Q4_K_M` |
| OLMoE 1B-7B | `hf.co/allenai/OLMoE-1B-7B-0125-Instruct-GGUF:Q4_K_M` |
| Aya Expanse 8B | `hf.co/bartowski/aya-expanse-8b-GGUF:Q4_K_M` |
| DeepSeek-R1 671B | `deepseek-r1:671b` |
| DeepSeek-V3 671B | `deepseek-v3:671b` |
| DeepSeek-R1 Distill Llama 70B hf.co/bartowski/DeepSeek-R1-Distill-Llama-70B-GGUF:Q4_K_M | |
| DeepSeek-R1 Distill Qwen 32B hf.co/bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF:Q4_K_M | |
| DeepSeek-R1 Distill Qwen 14B hf.co/bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF:Q4_K_M | |
| DeepSeek-R1 0528 Qwen3 8B | `hf.co/bartowski/deepseek-ai_DeepSeek-R1-0528-Qwen3-8B-GGUF:Q4_K_M` |
| DeepSeek-R1 Distill Llama 8B hf.co/bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M | |
| DeepSeek-R1 Distill Qwen 7B | `hf.co/bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF:Q4_K_M` |
| DeepSeek-R1 Distill Qwen 1.5B hf.co/bartowski/DeepSeek-R1-Distill-Qwen-1.5B-GGUF:Q4_K_M | |
| DeepSeek-Coder-V2 Lite 16B | `hf.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF:Q4_K_M` |
| DeepSeek-V2 Lite 16B | `deepseek-v2:16b` |
| GLM-4.7 Flash 30B-A3B | `glm-4.7-flash:latest` |
| Falcon3 10B | `hf.co/tiiuae/Falcon3-10B-Instruct-GGUF:Q4_K_M` |
| Falcon3 7B | `hf.co/tiiuae/Falcon3-7B-Instruct-GGUF:Q4_K_M` |
| Falcon3 3B | `hf.co/tiiuae/Falcon3-3B-Instruct-GGUF:Q4_K_M` |
| EXAONE 3.5 32B | `hf.co/LGAI-EXAONE/EXAONE-3.5-32B-Instruct-GGUF:Q4_K_M` |
| EXAONE 3.5 7.8B | `hf.co/LGAI-EXAONE/EXAONE-3.5-7.8B-Instruct-GGUF:Q4_K_M` |
| EXAONE 3.5 2.4B | `hf.co/LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct-GGUF:Q4_K_M` |
| GLM-4 9B | `hf.co/bartowski/THUDM_GLM-4-9B-0414-GGUF:Q4_K_M` |
| SmolLM3 3B | `hf.co/ggml-org/SmolLM3-3B-GGUF:Q4_K_M` |
| Qwen3.5 27B | `hf.co/unsloth/Qwen3.5-27B-GGUF:Q4_K_M` |
| Qwen3.5 35B-A3B | `hf.co/unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M` |
| Qwen3.5 4B | `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` |
| Qwen3.5 2B | `hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M` |
| Qwen3.5 0.8B | `hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M` |

## Reading pictures

| Model | Its name |
|---|---|
| Qwen3.5 9B | `hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M` |
| Qwen3.5 122B-A10B | `qwen3.5:122b-a10b` |
| LLaVA 7B | `llava:7b` |
| LLaVA-Llama3 8B | `llava-llama3:8b` |
| LLaVA-Phi3 3.8B | `llava-phi3:3.8b` |
| Moondream 2 1.8B | `moondream:1.8b` |
| Granite 3.2 Vision 2B | `granite3.2-vision:2b` |
| MiniCPM-V 2.6 8B | `minicpm-v:8b` |
| GLM-OCR | `glm-ocr:latest` |
| DeepSeek-OCR 3B | `deepseek-ocr:latest` |
| Gemma 3n E4B | `gemma3n:e4b` |
| Gemma 3n E2B | `gemma3n:e2b` |
| Qwen2.5-VL 72B | `hf.co/ggml-org/Qwen2.5-VL-72B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 32B | `hf.co/ggml-org/Qwen2.5-VL-32B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 7B | `hf.co/ggml-org/Qwen2.5-VL-7B-Instruct-GGUF:Q4_K_M` |
| Qwen2.5-VL 3B | `hf.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF:Q4_K_M` |
| LFM2.5-VL 1.6B | `hf.co/LiquidAI/LFM2.5-VL-1.6B-GGUF:Q8_0` |
| LFM3-Omni 1.7B | `lfm3-omni:latest` |
| Nemotron 3 Omni 33B-A3B | `nemotron3:latest` |
| Qwen3.5 27B | `hf.co/unsloth/Qwen3.5-27B-GGUF:Q4_K_M` |
| Qwen3.5 35B-A3B | `hf.co/unsloth/Qwen3.5-35B-A3B-GGUF:Q4_K_M` |
| Qwen3.5 4B | `hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M` |
| Qwen3.5 2B | `hf.co/unsloth/Qwen3.5-2B-GGUF:Q4_K_M` |
| Qwen3.5 0.8B | `hf.co/unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M` |

## Deciding

| Model | Its name |
|---|---|
| Tev1 4B | `tev1:4b` |

## Hearing

| Model | Its name |
|---|---|
| Whisper large-v3 turbo | `hf.co/ggerganov/whisper.cpp:ggml-large-v3-turbo.bin` |
| Parakeet TDT 0.6B v2 | `hf.co/mudler/parakeet-cpp-gguf:tdt-0.6b-v2-f16.gguf` |

## Speaking

| Model | Its name |
|---|---|
| Kokoro 82M | `hf.co/hexgrad/Kokoro-82M:kokoro-v1_0.pth` |
| Qwen3 TTS 1.7B | `hf.co/Serveurperso/Qwen3-TTS-GGUF:qwen-talker-1.7b-customvoice-Q8_0.gguf` |
| OmniVoice | `hf.co/Serveurperso/OmniVoice-GGUF:omnivoice-base-BF16.gguf` |
| OmniVoice Q8_0 | `hf.co/Serveurperso/OmniVoice-GGUF:omnivoice-base-Q8_0.gguf` |

## Pictures

| Model | Its name |
|---|---|
| Z-Image Turbo | `hf.co/leejet/Z-Image-Turbo-GGUF:z_image_turbo-Q4_K.gguf` |
| FLUX.2 klein 4B | `hf.co/leejet/FLUX.2-klein-4B-GGUF:flux-2-klein-4b-Q4_0.gguf` |
| DreamShaper | `hf.co/Lykon/DreamShaper:DreamShaper_8_pruned.safetensors` |

## Music

| Model | Its name |
|---|---|
| ACE-Step 1.5 turbo | `hf.co/Serveurperso/ACE-Step-1.5-GGUF:acestep-v15-turbo-Q8_0.gguf` |
| ACE-Step 1.5 XL turbo | `hf.co/Serveurperso/ACE-Step-1.5-GGUF:acestep-v15-xl-turbo-Q8_0.gguf` |
| ACE-Step 1.5 XL base | `hf.co/Serveurperso/ACE-Step-1.5-GGUF:acestep-v15-xl-base-Q8_0.gguf` |
| Stable Audio 3 Medium | `hf.co/audio-cpp/audio.cpp-gguf:Stable-Audio-3-Medium-GGUF/stable-audio-3-medium-q8_0.gguf` |

## Video

| Model | Its name |
|---|---|
| Wan 2.2 5B | `hf.co/FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers:transformer/diffusion_pytorch_model.safetensors` |
| LTX-Video 0.9.8 distilled 2B hf.co/Lightricks/LTX-Video:ltxv-2b-0.9.8-distilled-fp8.safetensors | |

## Lip sync

| Model | Its name |
|---|---|
| LatentSync 1.5 | `hf.co/ByteDance/LatentSync-1.5:latentsync_unet.pt` |
| LatentSync 1.6 | `hf.co/ByteDance/LatentSync-1.6:latentsync_unet.pt` |
| MuseTalk 1.5 | `hf.co/TMElyralab/MuseTalk:musetalkV15/unet.pth` |

## Separating

| Model | Its name |
|---|---|
| Demucs v4 | `dl.fbaipublicfiles.com/demucs/hybrid_transformer:955717e8-8726e21a.th` |

## Any other model of a family AIGearbox runs can be fetched by its own name, from Hugging Face (hf.co/<maker>/<repo>:<quant>)

| Model | Its name |
|---|---|

## or from Ollama (name:tag): aigearbox check <name> --from hf|ollama says first whether it runs and fits.

| Model | Its name |
|---|---|
