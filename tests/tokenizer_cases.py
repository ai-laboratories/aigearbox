#!/usr/bin/env python3
import json
import os
import subprocess
import sys
import urllib.request

CASES = [
    "",
    "x",
    "\n",
    "   ",
    "Hello world",
    " Hello  world   ",
    "I'm sure you've done it, haven't you? THEY'LL say WE'D... 'S 'll ' alone",
    "1234567890 3.14159 1,000,000 $100 + 50% = ?!... --- ***",
    "line one\nline two\r\n\r\nline four\n\n\n",
    "\ttabs\t\tand    spaces\n    indented\n\t\n",
    "café naïve résumé",
    "café naïve ́alone",
    "你好，世界！这是一个测试。",
    "مرحبا بالعالم",
    "नमस्ते दुनिया",
    "日本語のテキストとカタカナ、ひらがな。",
    "Ελληνικά кириллица Ünïcödé ß ẞ ſ İı",
    "Emoji: \U0001F600\U0001F44D\U0001F3FD \U0001F1F7\U0001F1F4 family \U0001F468‍\U0001F469‍\U0001F467",
    "​ zero width ‍ joiner  nbsp em space",
    "def f(x):\n    return x**2  # square\n\nprint(f(3))\n",
    '{"a": [1, 2, 3], "b": null, "c": "two words"}',
    "https://example.com/path?q=1&r=two#frag",
    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Bucharest\"}}\n</tool_call>",
    "a<|im_start|>b<|im_end|>c<|im_end|><|im_end|>",
    "<|im_start|>user\nIn two sentences, what does a gearbox do?<|im_end|>\n<|im_start|>assistant\n<think>\n",
    ("A gearbox, also called a transmission, changes the speed and torque that an engine or motor delivers to the wheels or to a "
     "machine's shaft. Low gears multiply torque for starting and climbing; high gears let the engine turn slowly at speed.\n\n"
     "In cars it sits between the clutch and the drive shaft; in wind turbines it raises the rotor's slow turn to the generator's."),
]

def server_ids(url, text):
    req = urllib.request.Request(url.rstrip("/") + "/tokenize", json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=60))["tokens"]

def main():
    url, cases_dir, tool_dir, tool = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
    os.makedirs(cases_dir, exist_ok=True)
    names = []
    for i, text in enumerate(CASES):
        name = "case_%02d.txt" % i
        with open(os.path.join(cases_dir, name), "wb") as f:
            f.write(text.encode("utf-8"))
        names.append(name)
    out = subprocess.run(tool + [tool_dir.rstrip("/") + "/" + n for n in names], capture_output=True, text=True)
    if out.returncode != 0:
        print(out.stderr.strip())
        print("== tokenizer %d" % len(CASES))
        return 1
    ours = {}
    for line in out.stdout.splitlines():
        path, rest = line.split(":", 1)
        parts = rest.split()
        status = "not round" if parts[-2:] == ["not", "round"] else parts[-1]
        head = parts[:-2] if status == "not round" else parts[:-1]
        ours[os.path.basename(path)] = ([int(x) for x in head[0].split(",")] if head else [], status)
    bad = 0
    for i, (name, text) in enumerate(zip(names, CASES)):
        theirs = server_ids(url, text)
        ids, round_trip = ours.get(name, ([], "missing"))
        same = ids == theirs and round_trip == "round"
        bad += not same
        print("%s %2d %-40s %3d ids%s" % ("PASS" if same else "FAIL", i, repr(text[:36]), len(theirs),
                                          "" if same else "  ours %s (%s) theirs %s" % (ids, round_trip, theirs)))
    print("== tokenizer %d" % bad)
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
