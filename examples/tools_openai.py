import json
import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("AIGEARBOX_HOST", "http://127.0.0.1:8080") + "/v1", api_key="none")
tools = [{"type": "function", "function": {
    "name": "weather",
    "description": "The weather in a city now",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}}]
messages = [{"role": "user", "content": "Should I take an umbrella in Ottawa today?"}]
first = client.chat.completions.create(model="main", messages=messages, tools=tools)
call = first.choices[0].message.tool_calls[0]
print("the model asks:", call.function.name, call.function.arguments)
messages += [first.choices[0].message, {"role": "tool", "tool_call_id": call.id,
                                        "content": json.dumps({"city": "Ottawa", "sky": "rain", "celsius": 4})}]
print(client.chat.completions.create(model="main", messages=messages, tools=tools).choices[0].message.content)
