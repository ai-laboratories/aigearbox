# Examples

Each example asks a running server (`aigearbox serve`, at `http://127.0.0.1:8080` unless `AIGEARBOX_HOST` says another).

| Example | What it does |
|---|---|
| [chat.sh](./chat.sh) | A question to the main position's model with curl, its answer streamed |
| [chat_openai.py](./chat_openai.py) | The same with OpenAI's own Python library, unchanged but for its address |
| [tools_openai.py](./tools_openai.py) | A tool the model may call, and its answer once the tool has run |
| [speak_and_hear.sh](./speak_and_hear.sh) | Words said aloud by the tts position, then written back by the stt position |
| [picture.sh](./picture.sh) | A picture made by the image position |
| [positions.sh](./positions.sh) | Every position and its model, then the live view |
