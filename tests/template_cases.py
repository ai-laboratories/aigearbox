#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city, now.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city's name"},
                          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search_files", "description": "Finds files by words, with \"quotes\" and a \\ too.",
          "parameters": {"type": "object", "properties": {
              "query": {"type": "string"}, "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 10},
              "threshold": {"type": "number", "minimum": 0.5, "maximum": 1e-7, "multipleOf": 100.0},
              "tags": {"type": "array", "items": {"type": "string"}}, "exact": {"type": "boolean"},
              "where": {"type": "object", "properties": {"folder": {"type": "string", "description": "Dosar în română, 中文"}}}},
              "required": ["query"]}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Bucharest\", \"unit\": \"celsius\"}"}}
CALL2 = {"id": "call_2", "type": "function", "function": {"name": "search_files", "arguments": json.dumps(
    {"query": "invoices 2026", "limit": 5, "threshold": 0.75, "tags": ["tax", "q4"], "exact": False, "where": {"folder": "/home/ana"}})}}
U = {"role": "user", "content": "In two sentences, what does a gearbox do?"}

CASES = [
    ("one question", {"messages": [U]}),
    ("a system prompt", {"messages": [{"role": "system", "content": "You are brief."}, U]}),
    ("an empty system prompt", {"messages": [{"role": "system", "content": ""}, U]}),
    ("several turns", {"messages": [U, {"role": "assistant", "content": "It changes speed and torque."}, {"role": "user", "content": "And why?"}]}),
    ("a thought before the last question",
     {"messages": [U, {"role": "assistant", "content": "It changes speed.", "reasoning_content": "Keep it short."}, {"role": "user", "content": "More?"}]}),
    ("a thought inside the content", {"messages": [U, {"role": "assistant", "content": "<think>\nshort one\n</think>\n\nIt changes speed."},
                                                  {"role": "user", "content": "More?"}]}),
    ("thinking off", {"messages": [U], "chat_template_kwargs": {"enable_thinking": False}}),
    ("no generation prompt", {"messages": [U], "add_generation_prompt": False}),
    ("tools", {"messages": [{"role": "user", "content": "Weather in Bucharest?"}], "tools": [WEATHER, SEARCH]}),
    ("tools and a system prompt", {"messages": [{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather?"}], "tools": [WEATHER]}),
    ("a tool call and its answer",
     {"messages": [{"role": "user", "content": "Weather in Bucharest?"}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": 3, \"sky\": \"snow\"}"}], "tools": [WEATHER]}),
    ("a tool call with words before it",
     {"messages": [{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "Let me look.", "tool_calls": [CALL]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "cold"}], "tools": [WEATHER]}),
    ("two tool calls, two answers",
     {"messages": [{"role": "user", "content": "Weather and my invoices?"}, {"role": "assistant", "content": None, "tool_calls": [CALL, CALL2]},
                   {"role": "tool", "tool_call_id": "call_1", "content": "cold"}, {"role": "tool", "tool_call_id": "call_2", "content": "[]"},
                   {"role": "assistant", "content": "Cold, and no invoices."}, {"role": "user", "content": "Thanks"}], "tools": [WEATHER, SEARCH]}),
    ("a tool call with its arguments an object",
     {"messages": [{"role": "user", "content": "Find."}, {"role": "assistant", "content": "", "tool_calls": [
         {"id": "c9", "type": "function", "function": {"name": "search_files", "arguments": {"query": "x", "tags": ["a"], "where": {"folder": "/"}}}}]},
                   {"role": "tool", "tool_call_id": "c9", "content": "none"}], "tools": [SEARCH]}),
    ("content as parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}]}),
    ("a developer message", {"messages": [{"role": "developer", "content": "Answer in French."}, U]}),
    ("unicode and marks", {"messages": [{"role": "user", "content": "Ce face o cutie de viteze? 变速箱 🚗 \"quoted\" back\\slash\ttab"}]}),
    ("a user message that is a tool response",
     {"messages": [{"role": "user", "content": "Weather?"}, {"role": "assistant", "content": "", "tool_calls": [CALL]},
                   {"role": "user", "content": "<tool_response>\ncold\n</tool_response>"}], "tools": [WEATHER]}),
    ("whitespace around content", {"messages": [{"role": "user", "content": "  \n spaced out \n\n"}]}),
    ("no messages (refused)", {"messages": []}),
    ("a system message later (refused)", {"messages": [U, {"role": "system", "content": "late"}]}),
    ("no user question (refused)", {"messages": [{"role": "system", "content": "s"}]}),
]

def server_prompt(url, req):
    r = urllib.request.Request(url.rstrip("/") + "/apply-template", json.dumps(req).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(r, timeout=60))["prompt"], None
    except urllib.error.HTTPError as e:
        return None, e.read().decode("utf-8", "replace")[:160]

def main():
    url, cases_dir, tool_dir, tool = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(cases_dir, exist_ok=True)
    names = []
    for i, (_, req) in enumerate(CASES):
        name = "request_%02d.json" % i
        with open(os.path.join(cases_dir, name), "w", encoding="utf-8") as f:
            json.dump(req, f, ensure_ascii=False)
        names.append(name)
    out = subprocess.run(tool + [tool_dir.rstrip("/") + "/" + n for n in names], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr.strip())
        print("== template %d" % len(CASES))
        return 1
    ours = {os.path.basename(j["file"]): j for j in map(json.loads, out.stdout.splitlines())}
    bad = 0
    for i, ((what, req), name) in enumerate(zip(CASES, names)):
        theirs, their_err = server_prompt(url, req)
        mine = ours.get(name, {})
        if theirs is None:
            same = "error" in mine
            detail = "" if same else "  ours rendered, theirs refused: %s" % their_err
        else:
            same = mine.get("prompt") == theirs
            if same:
                detail = ""
            elif "error" in mine:
                detail = "  ours refused: %s" % mine["error"]
            else:
                a, b = mine["prompt"], theirs
                k = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
                detail = "  first differs at %d: ours %r theirs %r" % (k, a[max(0, k - 30):k + 40], b[max(0, k - 30):k + 40])
        bad += not same
        print("%s %2d %-42s%s" % ("PASS" if same else "FAIL", i, what, detail))
    print("== template %d" % bad)
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
