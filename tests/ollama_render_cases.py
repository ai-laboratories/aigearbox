import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

REF, OURS = sys.argv[1], sys.argv[2]
ONLY = set(sys.argv[3:])

RENDERERS = ["qwen3.5", "tev1", "qwen3.8", "d3", "ornith", "qwen4", "mimo-v2.6", "qwen3-coder", "qwen3-vl-instruct", "qwen3-vl-thinking",
             "gemma4", "gemma4-small", "gemma4-large", "gemma4-nemotron", "lfm2", "lfm2-thinking", "functiongemma", "cogito",
             "deepseek3.1", "olmo3", "olmo3.1", "olmo3-think", "olmo3-32b-think", "nemotron-3-nano", "nemotron-3.5-nano", "nemotron-3.5-super", "glm-4.7", "glm-ocr", "lfm3", "lfm3-omni", "lfm3-audio", "inkling2"]
PARSERS = ["qwen3.5", "qwen4", "ornith", "qwen3-coder", "lfm3-omni", "passthrough", "gemma4", "gemma4-no-thinking", "lfm2", "lfm2-thinking", "ministral", "qwen3", "qwen3-thinking",
           "qwen3-vl-instruct", "qwen3-vl-thinking", "functiongemma", "cogito", "deepseek3", "olmo3", "olmo3-think", "nemotron-3-nano",
           "nemotron-3.5-nano", "glm-4.7"]

IMG = "aGVsbG8="
ARGS = {"city": "Paris", "days": 3, "metric": True, "extra": {"b": 1, "a": [1, 2.5, "x <y> & z"]}, "none": None, "big": 1e21,
        "mid": 1000000, "f": 0.5, "small": 0.00001, "s": "multi\nline   text"}
M = {
    "sys": {"role": "system", "content": "You are helpful.  \n"},
    "dev": {"role": "developer", "content": "Be terse."},
    "user": {"role": "user", "content": "Hi <b>there</b> & \"you\"\n"},
    "user_img": {"role": "user", "content": "Look [img] here", "images": [IMG]},
    "user_img2": {"role": "user", "content": "two pics", "images": [IMG, IMG]},
    "asst": {"role": "assistant", "content": "Hello!"},
    "asst_think": {"role": "assistant", "content": "The answer is 4.", "thinking": "  2+2=4\n"},
    "asst_tagged": {"role": "assistant", "content": "<think>inner thought</think>\n\nVisible"},
    "asst_call": {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": "get_weather", "arguments": ARGS}}]},
    "asst_call2": {"role": "assistant", "content": "Let me check.", "thinking": "need two", "tool_calls": [
        {"id": "call_1", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
        {"id": "call_2", "function": {"name": "ping", "arguments": {}}}]},
    "tool1": {"role": "tool", "content": "{\"temp\": 20}", "tool_call_id": "call_1", "tool_name": "get_weather"},
    "tool2": {"role": "tool", "content": "pong", "tool_call_id": "call_2"},
    "user_toolresp": {"role": "user", "content": "<tool_response>\nx\n</tool_response>"},
    "prefill": {"role": "assistant", "content": "Sure, "},
    "odd": {"role": "narrator", "content": "aside"},
    "asst_g4": {"role": "assistant", "content": "<|channel>thought\nhidden<channel|>  shown  ", "thinking": "visible thought"},
    "tool_img": {"role": "tool", "content": "see [img]", "images": [IMG], "tool_call_id": "call_1"},
    "asst_nullargs": {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "function": {"name": "ping", "arguments": None}}]},
    "user_think": {"role": "user", "content": "Explain it /think please </think> x"},
    "user_nothink": {"role": "user", "content": " Short answer /no_think\n"},
    "sys_nothink": {"role": "system", "content": "Rules //no_thinkthink /no_/thinkthink"},
    "uni": {"role": "USER", "content": "  ünïcödé \t ok \x01"},
    "tool1b": {"role": "tool", "content": "{\"wind\": 3}", "tool_call_id": "call_1"},
    "user_vimg": {"role": "user", "content": "Here <|vision_start|><|image|><|vision_end|> it is", "images": [IMG]},
    "asst_cont": {"role": "assistant", "content": "Done. CONTINUE_FINAL_MESSAGE_TAG "},
}
SHAPES = [
    ["user"], ["sys", "user"], ["sys", "user", "asst_think", "user"], ["sys", "user", "asst_call", "tool1", "user"],
    ["user", "asst_call2", "tool2", "tool1"], ["sys", "user", "prefill"], ["dev", "user", "sys", "user"],
    ["user_img", "asst", "user_img2"], ["user", "asst_tagged", "user"], ["user_toolresp"], [], ["sys"], ["odd", "user"],
    ["user", "asst_call", "tool1"], ["uni"], ["sys", "user", "asst_call"],
    ["user", "asst_call", "tool1", "asst", "user"], ["user", "asst_g4"], ["dev", "user", "asst_g4", "asst", "user"],
    ["user", "asst_call2", "tool_img", "tool2", "asst_think"],
    ["user", "asst_nullargs", "tool1", "user"],
    ["sys_nothink", "user_think"], ["user_nothink", "asst", "user_think", "asst_call", "tool1"], ["sys", "user", "asst_tagged", "user_nothink"],
    ["user", "asst_call", "tool1", "tool1b", "user"], ["user_vimg", "asst_cont", "user"], ["sys", "user", "asst_cont"],
]
T1 = {"type": "function", "function": {"name": "get_weather", "description": "Get <the> weather & more", "parameters": {
    "type": "object", "required": ["city"], "properties": {
        "city": {"type": "string", "description": "City name"},
        "days": {"type": ["integer", "null"], "minimum": 1, "maximum": 10.0},
        "metric": {"type": "boolean"},
        "extra": {"type": "object", "properties": {"z": {"type": "string"}, "a": {"type": "number"}}, "additionalProperties": False},
        "none": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "unit": {"type": "string", "enum": ["c", "f"], "default": "c"}}}}}
T2 = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}
T3 = {"type": "function", "function": {"name": "list_ops", "description": "", "parameters": {"type": "object", "$defs": {"x": {"type": "string"}},
      "properties": {"ops": {"type": "array", "items": {"$ref": "#/$defs/x"}, "description": "ops list"}}, "strict": True}}}
T4 = {"type": "function", "function": {"name": "plan", "description": "Plan it", "parameters": {"type": "object", "required": ["steps"], "properties": {
    "steps": {"type": "array", "description": "the steps", "items": {"type": "object", "properties": {"name": {"type": "string"}, "n": {"type": "integer"}},
              "required": ["name"]}},
    "mode": {"type": "string", "enum": ["fast", "slow", 3]},
    "opt": {"type": ["string", "null"], "nullable": True},
    "nested": {"type": "object", "properties": {"deep": {"type": "object", "properties": {"x": {"type": "boolean"}}}}},
    "bare": {"type": "object", "additionalProperties": {"type": "string"}, "items": {"type": "string"}},
    "u": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
    "tags": {"type": "array", "items": {"type": "string", "enum": ["a", "b"], "maxItems": 2.5}},
    "big": {"type": "number", "default": 1e21}}}}}
T5 = {"type": "function", "function": {"name": "odd", "description": "  Odd \u00a0 tool\t", "parameters": {"type": "object", "required": ["q"],
    "properties": {"q": {"type": "string", "description": "\u00e9\u00a0x\x7f", "enum": ["a\u00a0b", "tab\tq", "\u2028line", "\U0001F600 \x1b", 1.5, 2, 1e21, True, None]},
                   "w": {"type": ["string", "integer", "null"], "x-custom": {"k": [1, 2.0, "\u00e9"], "a": None}, "pattern": "^a\"b\\$"}},
    "additionalProperties": False}}}
TOOLSETS = [None, [], [T1], [T1, T2, T3], [T4], [T4, T1], [T5, T3]]
THINKS = ["absent", True, False, "low", "medium", "high", "xhigh", "max", "bogus", "none", "minimal", " max\u001f "]

OPENAI = [
    {"messages": [{"role": "system", "content": "Sys"}, {"role": "user", "content": [{"type": "text", "text": "part one"},
      {"type": "image_url", "image_url": {"url": "data:image/png;base64," + IMG}}, {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "user", "content": "weather?"}, {"role": "assistant", "content": None, "reasoning": "think first",
      "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\", \"days\": 2}"}}]},
      {"role": "tool", "tool_call_id": "c1", "content": "cold"}, {"role": "user", "content": "thanks"}], "tools": [T1]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": [], "tool_calls": [{"id": "c9", "type": "function",
      "function": {"name": "ping", "arguments": "{}"}}]}, {"role": "tool", "name": "ping", "content": [{"type": "text", "text": "po"},
      {"type": "text", "text": "ng"}]}], "tools": [T2]},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "minimal"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "high"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "xhigh"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning": {"effort": "low"}},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "bogus"},
    {"messages": [{"role": "Tool", "content": "odd role"}, {"role": "user", "content": "y"}]},
    {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function",
      "function": {"name": "ping", "arguments": "null"}}]}, {"role": "tool", "tool_call_id": "c2", "content": "pong"}], "tools": [T2]},
]

OUTPUTS = [
    "Let me think.\n</think>\n\nThe answer is 4.",
    "<think>\nreasoning here\n</think>\n\nanswer",
    "  <think>x</think>y",
    "thinking without close",
    "Plan.\n</think>\n\nSure.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n"
    "<parameter=metric>\nTrue\n</parameter>\n<parameter=extra>\n{\"b\": 1, \"a\": [1, 2.5]}\n</parameter>\n<parameter=none>\nnull\n</parameter>\n"
    "<parameter=unit>\nc & <f>\n</parameter>\n</function>\n</tool_call>",
    "I will call.<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n"
    "<function=ping>\n</function>\n</tool_call>  trailing",
    "content only <tool_call",
    "x</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=days>\nabc\n</parameter>\n<parameter=metric>\nyes\n</parameter>\n</function>\n</tool_call>",
    "</think><tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</function>\n</tool_call>",
    "</think>ok<tool_call><function=get_weather><parameter=city>a &amp; b</parameter></function></tool_call>",
    "</think>ok<tool_call><function=get_weather><parameter=city>a &foo; b</parameter></function></tool_call>",
    "</think>r<tool_call>\r\n<function=get_weather>\r\n<parameter=city>\r\nRome\r\n</parameter>\r\n</function>\r\n</tool_call>",
    "</think><tool_call>\n<function=get_weather>\n<parameter=days>\n1e3\n</parameter>\n<parameter=extra>\n{bad json\n</parameter>\n"
    "<parameter=x=y>\n<b=c>\n</parameter>\n</function>\n</tool_call>",
    "</think>\n\n<tool_call>\n<function=unknown_tool>\n<parameter=a>\n12\n</parameter>\n</function>\n</tool_call> after",
    "\n\n</think>\n\n",
    "<think></think>",
    "a  \n</think>   \n  b  ",
    "<|channel>thought\nI think.<channel|>The answer.",
    "Hi <|tool_call>call:get_weather{city:<|\"|>Paris & <you><|\"|>,days:3,metric:true,extra:{b:1,a:[1,2.5]}}<tool_call|>",
    "<|tool_call>call:get_weather{city:'Paris',days:2}<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>Paris}<tool_call|> after",
    "<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|><tool_call|>",
    "<|tool_call>call:get_weather{extra:[{a:1],city:<|\"|>x<|\"|>}<tool_call|>",
    "<|tool_call>call:get_weather{city:New York, NY}<tool_call|>",
    "<|tool_call>call:get_weather{days:3,city:Paris<tool_call|>",
    "<|tool_call>call:ping{}<tool_call|><|tool_response> <tool_call|> then",
    "<|tool_call>call:ping{}<tool_call|><|tool_",
    "<|tool_call>bogus<tool_call|>",
    "<|tool_call>call:noparen<tool_call|>",
    "thought only<channel|>after",
    "abc <|chan",
    "<|channel>thought",
    "<|channel>though",
    "<|tool_call>call:get_weather{\u00fcber:1,city:<|\"|>a<|\"|>,\"q\":2}<tool_call|>",
    "<|tool_call>call:get_weather{city:<|\"|>a<|\"|>}<tool_call|><|tool_call>call:ping{}<tool_call|>",
    "<|tool_call>call:get_weather{city:unclosed",
    "<think>\nhmm\n</think>\n\nIt is <|tool_call_start|>[get_weather(city=\"Paris\", days=3, metric=True, extra={'a': [1, 2.5], 'b': None})]<|tool_call_end|> done",
    "<|tool_call_start|>[get_weather(city='Rome'),ping()]<|tool_call_end|><|tool_call_start|>[ping()]<|tool_call_end|>",
    "get_weather(city=\"Oslo\")",
    "[unknown_tool(a=1)]",
    "<|tool_call_start|>[get_weather(city=)]<|tool_call_end|> tail",
    "<|tool_call_start|>[get_weather(city=\"a, (b)\", n=1e3, x=nan, y=[1,'two',True])]<|tool_call_end|>",
    "   <think>x</think>",
    "<thi",
    "[THINK]reason here[/THINK]  Answer [TH",
    "Sure [TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\", \"days\": 2}",
    "[TOOL_CALLS]ping[ARGS]{}[TOOL_CALLS]get_weather[ARGS]{\"extra\":{\"a\":[1,{\"b\":\"}\"}]}} after",
    "[TOOL_CALLS]nope[ARGS]{\"a\":1}",
    "[TOOL_CALLS]ping[ARGS]{bad}",
    "[TOOL_CALLS]ping[ARG",
    "I'll look.\n</think>\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"n\": 2}}\n</tool_call>\n<tool_call>{\"name\":\"ping\",\"arguments\":null}</tool_call> tail",
    "<tool_call>{\"Name\": \"ping\", \"index\": 7}</tool_call>",
    "<tool_call>{\"name\": \"\", \"arguments\": {}}</tool_call>",
    "<tool_call>{\"name\": \"ping\", \"index\": 1.5}</tool_call>",
    "<tool_call>{not json}</tool_call>",
    "<tool_call>null</tool_call>",
    "Sure<start_function_call>call:get_weather{city:<escape>Paris, FR<escape>,days:3,metric:true,extra:{b:1,a:[1,2.5]}}<end_function_call>",
    "<start_function_call>call:ping{}<end_function_call><start_function_call>call:get_weather{days: 5,n:5abc,x:007,y:[],z:-1.5e3,w:+inf}<end_function_call>after",
    "<start_function_call>no call here<end_function_call> tail <start_func",
    "<start_function_call>call:get_weather{a:<escape>x,y<escape>,b:{c:<escape>}<escape>,d:2},e}<end_function_call>",
    "<start_function_call>call:multi\nline{a:1}\n{b:2}<end_function_call>",
    "Let me check.\n</think>\n\nOk <｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{\"city\": \"Paris\", \"days\": 2}<｜tool▁call▁end｜><｜tool▁call▁begin｜>ping<｜tool▁sep｜>null<｜tool▁call▁end｜><｜tool▁calls▁end｜> done",
    "thinking...</think><｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n```json\n{\"city\": \"Oslo\"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>ping\n```json\n{}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "text <｜tool▁output▁begin｜>out one<｜tool▁output▁end｜> more <｜tool▁outputs▁begin｜><｜tool▁output▁begin｜>x<｜tool▁output▁end｜>\n<｜tool▁output▁begin｜>y<｜tool▁output▁end｜><｜tool▁outputs▁end｜> end",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>bad call<｜tool▁call▁end｜><｜tool▁calls▁end｜>after",
    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{not json}<｜tool▁call▁end｜> <｜tool▁call▁begin｜>ping<｜tool▁sep｜>{}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
    "<function_calls>get_weather(city=\"Paris\", days=3, extra={'a': [1, 2.5], \"b\": None})\nping()</function_calls> after",
    "Sure <function_calls>bad line here</function_calls>tail",
    "text <function_ca",
    "<function_calls>get_weather(s='it\\'s', n=-0.5e2, t=True, x=nil, e=[], o={})</function_calls>",
    "Thinking here </think> answer <function_calls>ping()</function_calls>",
    "  \n<think>\n plan \n</think>\n\n  final",
    "reason first <tool_call>\n<function=ping>\n</function>\n</tool_call>",
    "<thi",
    "<think>plan</think>Sure.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>3</arg_value></tool_call>",
    "reason</think>\n\n<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Rome & <Milan> \"x\"</arg_value>\n</tool_call>\nafter",
    "<tool_call>get_weather city</arg_key><arg_value>Paris</arg_value></tool_call>",
    "<tool_call>get_weather<arg_key>city<arg_value>Paris</tool_call>",
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>",
    "<tool_call>nope<arg_key>x</arg_key><arg_value>1</arg_value>",
    "<tool_call>ping</tool_call><tool_call>get_weather<arg_key> metric </arg_key><arg_value>\nTRUE\n</arg_value><arg_key>days</arg_key><arg_value>null</arg_value></tool_call>",
    "<tool_call>get_weather<arg_key>city</arg_key><arg_value>a]]>b</arg_value></tool_call>",
]
LASTS = [None, {"role": "assistant", "content": "Sure, "}, {"role": "assistant", "content": ""}, {"role": "user", "content": "q"},
         {"role": "tool", "content": "r"}]

def chunkings(s):
    yield [s]
    yield list(s) if s else [""]
    yield [s[i:i + 3] for i in range(0, len(s), 3)] or [""]
    yield [s[i:i + 7] for i in range(0, len(s), 7)] + [""]

def run(binary, case):
    p = subprocess.run([binary], input=json.dumps(case).encode(), capture_output=True, timeout=60)
    return p.stdout

def render_cases():
    for r in RENDERERS:
        if ONLY and r not in ONLY:
            continue
        for shape in SHAPES:
            for tools in TOOLSETS:
                for th in THINKS:
                    c = {"renderer": r, "messages": [M[k] for k in shape]}
                    if tools is not None:
                        c["tools"] = tools
                    if th != "absent":
                        c["think_value"] = th
                    yield c
        for o in OPENAI:
            yield {"renderer": r, "openai": o}

def parse_cases():
    for p in PARSERS:
        if ONLY and p not in ONLY:
            continue
        for out in OUTPUTS:
            for ch in chunkings(out):
                for th in ["absent", True, False]:
                    for last in LASTS:
                        for tools in [None, [T1, T2, T4]]:
                            c = {"parser": p, "chunks": ch}
                            if th != "absent":
                                c["think_value"] = th
                            if last is not None:
                                c["last"] = last
                            if tools is not None:
                                c["tools"] = tools
                            yield c

def ordered(b):
    return json.loads(b, object_pairs_hook=lambda kv: kv)

def compare(case):
    a, b = run(REF, case), run(OURS, case)
    if a == b:
        return None
    if "renderer" in case:
        if a == b:
            return None
        pa, ma = (a.split(b"\x00META", 1) + [b""])[:2]
        pb, mb = (b.split(b"\x00META", 1) + [b""])[:2]
        if pa.startswith(b"FAILED") and pb.startswith(b"FAILED") and ma == mb:
            return None
        return (case, a, b)
    try:
        ja, jb = ordered(a), ordered(b)
    except Exception:
        return (case, a, b)
    if ja == jb:
        return None
    da, db = dict(ja), dict(jb)
    sa, sb = da.get("steps") or [], db.get("steps") or []
    if [k for k, _ in ja if k != "steps"] == [k for k, _ in jb if k != "steps"] and all(da[k] == db[k] for k in da if k != "steps") and len(sa) == len(sb):
        same = True
        for x, y in zip(sa, sb):
            dx, dy = dict(x), dict(y)
            if ("err" in dx) != ("err" in dy):
                same = False
            elif "err" not in dx and x != y:
                same = False
        if same:
            return None
    return (case, a, b)

def main():
    cases = list(render_cases()) + list(parse_cases())
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(compare, cases))
    bad = [r for r in res if r]
    print(f"{len(cases) - len(bad)} of {len(cases)} the same as Ollama's own")
    import collections
    print("failing inputs:", collections.Counter(json.dumps(c.get("chunks") or c.get("messages") or c.get("openai"))[:90] for c, _, _ in bad).most_common(8))
    for case, a, b in bad[:12]:
        print("CASE", json.dumps(case)[:600])
        print("  OLLAMA", a[:1500])
        print("  OURS  ", b[:1500])
    sys.exit(1 if bad else 0)

main()
