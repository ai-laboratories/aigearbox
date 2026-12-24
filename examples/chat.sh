#!/bin/sh
set -eu
H=${AIGEARBOX_HOST:-http://127.0.0.1:8080}
curl -sN "$H/v1/chat/completions" -H 'content-type: application/json' -d '{
  "model": "main",
  "stream": true,
  "messages": [{"role": "user", "content": "Explain in three sentences how a rainbow forms."}]
}' | sed -n 's/^data: //p' | grep -v '^\[DONE\]' | python3 -c '
import json, sys
for line in sys.stdin:
    delta = json.loads(line)["choices"][0].get("delta", {})
    print(delta.get("content") or "", end="", flush=True)
print()'
