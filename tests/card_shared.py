import json, os, shlex, socket, subprocess, sys, threading, time, urllib.error, urllib.parse, urllib.request

U, WHAT, T0 = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "load", time.time()
Q = os.environ.get("CHAT", "hf.co/unsloth/Qwen3.5-9B-GGUF:Qwen3.5-9B-Q4_K_M.gguf")
F = os.environ.get("PICTURES", "hf.co/leejet/FLUX.2-klein-4B-GGUF:flux-2-klein-4b-Q4_0.gguf")
P = {"model": F, "prompt": "a red fox sitting in fresh snow at dawn, photograph", "size": "1024x1024", "response_format": "b64_json"}
fails = 0

def ask(path, body, t=600):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=t) as f: return f.status, f.read()
    except urllib.error.HTTPError as e: return e.code, e.read()

def smi(what): return subprocess.run(["nvidia-smi", what, "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()
def card(): return int(smi("--query-gpu=memory.used")[0])
def say(*a): print(f"{time.time() - T0:6.1f} s ", *a, flush=True)
def check(name, ok):
    global fails; fails += not ok; print("PASS" if ok else "FAIL", name, flush=True)

def chat(words, most=5):
    return ask("/v1/chat/completions", {"model": Q, "messages": [{"role": "user", "content": words}], "max_tokens": most, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})

def picture(seed, out):
    a = time.time(); st, b = ask("/v1/images/generations", {**P, "seed": seed}); out.append((st, len(b)))
    say(f"picture: {st} in {time.time() - a:.1f} s", f"{len(b)} bytes" if st == 200 else b[:300], f"card {card()} MiB")

def load():
    stop = threading.Event()
    def chats():
        n = 0
        while not stop.is_set():
            n += 1; a = time.time(); st, b = chat(f"Write a long story about harbour number {n}.", 500); say(f"chat {n}: {st} in {time.time() - a:.1f} s", "" if st == 200 else b[:200])
    ask("/aigearbox/mosaic", {"turn_s": 10}); chat("Say ok."); out, t = [], threading.Thread(target=chats); t.start(); time.sleep(2)
    for seed in range(41, 45): picture(seed, out)
    stop.set(); t.join(); check("four pictures made while the 9B answered", [x[0] for x in out] == [200] * 4)

def hard():
    out = []; picture(41, out); want = out[0][1]
    def killed(n):
        got = []; ts = [threading.Thread(target=picture, args=(41, got)) for _ in range(n)]; [t.start() for t in ts]; time.sleep(3.5)
        for p in map(int, smi("--query-compute-apps=pid")): os.kill(p, 9)
        [t.join() for t in ts]; return got
    check("its worker killed in the middle: the same picture is made", killed(1) == [(200, want)])
    check("two asked at once, the worker killed: both are made", killed(2) == [(200, want)] * 2)
    at = urllib.parse.urlsplit(U); s = socket.create_connection((at.hostname, at.port)); b = json.dumps({**P, "seed": 41}).encode()
    s.sendall(b"POST /v1/images/generations HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(b) + b); time.sleep(3); s.close(); time.sleep(4)
    check("hung up in the middle, then the 9B answers", chat("Say ok.")[0] == 200)
    out = []; picture(41, out); check("and a picture after it", out == [(200, want)])

def hog():
    out = []; chat("Say ok."); time.sleep(3); t = threading.Thread(target=picture, args=(41, out)); t.start()
    while card() > 2000: time.sleep(0.1)
    while card() < 4500: time.sleep(0.05)
    h = subprocess.Popen(shlex.split(sys.argv[3]), stdout=subprocess.PIPE, text=True); say(h.stdout.readline().strip()); t.join()
    check("another program took the card in the middle: the picture is made", out[-1][0] == 200)
    h.wait(); picture(41, out); check("and once that program is gone", out[-1][0] == 200)

def call():
    size = {**{f"extra_{i}": {"type": "number"} for i in range(30)}, "height": {"type": "number"}, "diameter": {"type": "number"}}
    tool = {"type": "function", "function": {"name": "add_cylinder", "description": "Add a cylinder. Give its size with `diameter` first, then `height`.", "parameters": {"type": "object", "properties": {
        "name": {"type": "string"}, "size": {"type": "object", "properties": size, "additionalProperties": False}}, "required": ["name", "size"]}}}
    for i, (d, h) in enumerate(((17, 26), (40, 5), (12, 80))):
        st, b = ask("/v1/chat/completions", {"model": Q, "messages": [{"role": "user", "content": f"Add a cylinder named part{i}: diameter {d} mm, then height {h} mm. Write the diameter first."}],
                                             "tools": [tool], "temperature": 0, "max_tokens": 1500, "chat_template_kwargs": {"enable_thinking": False}})
        c = (json.loads(b)["choices"][0]["message"].get("tool_calls") or [{}])[0].get("function", {}) if st == 200 else {}
        check(f"diameter {d}, then height {h}: {c.get('arguments')}", json.loads(c.get("arguments") or "{}").get("size") == {"diameter": d, "height": h})

{"load": load, "hard": hard, "hog": hog, "call": call}[WHAT]()
sys.exit(1 if fails else 0)
