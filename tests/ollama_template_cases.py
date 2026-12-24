#!/usr/bin/env python3
import glob, json, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REF, OURS = sys.argv[1], sys.argv[2:]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "The weather now in a city & <its> \"forecast\"", "parameters": {"type": "object", "required": ["city"],
          "properties": {"city": {"type": "string", "description": "the city"}, "unit": {"type": "string", "enum": ["c", "f"]}, "days": {"type": ["integer", "null"], "minimum": 1}}}}},
         {"type": "function", "function": {"name": "add", "description": "", "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}}}}]
C = {
    "one user": {"messages": [{"role": "user", "content": "Hello"}]},
    "system+user": {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi there"}]},
    "multi turn": {"messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Q1"}, {"role": "assistant", "content": "A1", "thinking": "t1"}, {"role": "user", "content": "Q2"}]},
    "assistant last": {"messages": [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "partial"}]},
    "tools": {"messages": [{"role": "user", "content": "Weather in Paris?"}], "tools": tools},
    "tool round": {"messages": [{"role": "user", "content": "Weather in Paris?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"index": 0, "name": "get_weather", "arguments": {"city": "Paris", "days": 3, "x": 2.5}}}]},
                              {"role": "tool", "content": "{\"t\": 12}", "tool_name": "get_weather"}, {"role": "user", "content": "And Rome?"}], "tools": tools},
    "think on": {"messages": [{"role": "user", "content": "2+2?"}], "think": True},
    "think off": {"messages": [{"role": "user", "content": "2+2?"}], "think": False},
    "users merged": {"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}]},
    "openai: tool round": {"openai": {"model": "m", "tools": tools, "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "12 C"}, {"role": "user", "content": "And Rome?"}]}},
    "openai: parts": {"openai": {"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]},
        {"role": "assistant", "content": "ok", "reasoning": "hm"}, {"role": "user", "content": "next"}]}},
    "openai: effort none": {"openai": {"model": "m", "reasoning_effort": "none", "messages": [{"role": "user", "content": "2+2?"}]}},
}
same = diff = refused = 0
reasons = {}
for f in sorted(glob.glob(f"{HERE}/ollama_templates/*.tmpl")):
    name = os.path.basename(f)[:-5]
    t = open(f).read()
    for cn, conv in C.items():
        body = json.dumps({"template": t, **conv})
        ref = subprocess.run([REF], input=body, capture_output=True, text=True, timeout=60).stdout
        ours = subprocess.run(OURS, input=body, capture_output=True, text=True, timeout=60).stdout
        if ours.startswith("REFUSED:"):
            refused += 1; reasons.setdefault(ours[:160], []).append(name); break
        if ref == ours: same += 1
        else:
            diff += 1
            if diff <= int(os.environ.get("SHOW", "8")):
                i = next((k for k in range(min(len(ref), len(ours))) if ref[k] != ours[k]), min(len(ref), len(ours)))
                print(f"APART {name} | {cn} at {i}\n   ollama: {ref[max(0,i-60):i+80]!r}\n   ours:   {ours[max(0,i-60):i+80]!r}")
    body = json.dumps({"template": t, "messages": [], "tags": True})
    ref = subprocess.run([REF], input=body, capture_output=True, text=True, timeout=60).stdout
    ours = subprocess.run(OURS, input=body, capture_output=True, text=True, timeout=60).stdout
    if ref == ours: same += 1
    else: diff += 1; print(f"APART {name} | tags: ollama {ref!r}, ours {ours!r}")
for r, ns in reasons.items(): print(f"REFUSED x{len(ns)}: {r} ({', '.join(ns[:5])})")
print(f"{same} the same, {diff} apart, {refused} templates refused")
print(f"== ollama_template {diff + refused}")
