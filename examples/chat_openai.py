import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("AIGEARBOX_HOST", "http://127.0.0.1:8080") + "/v1", api_key="none")
reply = client.chat.completions.create(
    model="main",
    messages=[{"role": "system", "content": "You answer briefly."},
              {"role": "user", "content": "What is the capital of Canada?"}],
)
print(reply.choices[0].message.content)
