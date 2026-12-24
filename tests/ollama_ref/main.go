package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/thinking"
)

func main() {
	var in struct {
		Template string        `json:"template"`
		Messages []api.Message `json:"messages"`
		Tools    api.Tools     `json:"tools"`
		Think    *bool         `json:"think"`
		OpenAI   json.RawMessage `json:"openai"`
		Tags     bool `json:"tags"`
		Renderer string          `json:"renderer"`
		Parser   string          `json:"parser"`
		ThinkV   *api.ThinkValue `json:"think_value"`
		Last     *api.Message    `json:"last"`
		Chunks   []string        `json:"chunks"`
	}
	if err := json.NewDecoder(os.Stdin).Decode(&in); err != nil {
		fmt.Print("BAD INPUT: ", err)
		os.Exit(1)
	}
	if len(in.OpenAI) > 0 {
		var oreq openai.ChatCompletionRequest
		if err := json.Unmarshal(in.OpenAI, &oreq); err != nil { fmt.Print("BAD OPENAI: ", err); os.Exit(1) }
		creq, err := openai.FromChatRequest(oreq)
		if err != nil { fmt.Print("FAILED: ", err); return }
		in.Messages, in.Tools = creq.Messages, creq.Tools
		if creq.Think != nil { b := creq.Think.Bool(); in.Think = &b; in.ThinkV = creq.Think }
	}
	if in.Renderer != "" {
		renderers.RenderImgTags = true
		out, err := renderers.RenderWithRenderer(in.Renderer, in.Messages, in.Tools, in.ThinkV)
		if err != nil {
			fmt.Print("FAILED: ", err)
		} else {
			fmt.Print(out)
		}
		meta, _ := json.Marshal(map[string]any{"bos": renderers.LeadingBOSForRenderer(in.Renderer), "thinking": renderers.ThinkingForRenderer(in.Renderer)})
		fmt.Print("\x00META", string(meta))
		return
	}
	if in.Parser != "" {
		p := parsers.ParserForName(in.Parser)
		if p == nil {
			fmt.Print("UNKNOWN")
			return
		}
		tools := p.Init(in.Tools, in.Last, in.ThinkV)
		type step struct {
			Content  string         `json:"content"`
			Thinking string         `json:"thinking"`
			Calls    []api.ToolCall `json:"calls"`
			Err      string         `json:"err,omitempty"`
		}
		out := struct {
			Tools     []api.Tool `json:"tools"`
			Close     []string   `json:"close"`
			Preserved []string   `json:"preserved"`
			Tool      bool       `json:"tool"`
			Thinking  bool       `json:"thinking"`
			Steps     []step     `json:"steps"`
		}{tools, p.ThinkingClose(), p.PreservedTokens(), p.HasToolSupport(), p.HasThinkingSupport(), nil}
		for i, c := range in.Chunks {
			content, thinking, calls, err := p.Add(c, i == len(in.Chunks)-1)
			st := step{Content: content, Thinking: thinking, Calls: calls}
			if err != nil {
				st.Err = err.Error()
			}
			out.Steps = append(out.Steps, st)
		}
		b, _ := json.Marshal(out)
		fmt.Print(string(b))
		return
	}
	t, err := template.Parse(in.Template)
	if err != nil {
		fmt.Print("REFUSED: ", err)
		return
	}
	if in.Tags {
		o, c := thinking.InferTags(t.Template)
		fmt.Print(o, "|", c)
		return
	}
	v := template.Values{Messages: in.Messages, Tools: in.Tools}
	if in.Think != nil {
		v.Think, v.IsThinkSet = *in.Think, true
	}
	var b bytes.Buffer
	if err := t.Execute(&b, v); err != nil {
		fmt.Print("FAILED: ", err)
		return
	}
	fmt.Print(b.String())
}
