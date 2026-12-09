package sessions

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"strings"
)

// DeepSeek Harness (dsh) keeps a session's conversation in the file dsh.go
// parses: the header, then an event a line, a packed one (session.v<N>.jsonl[.zstd])
// opened by dshOpen. dsh only appends to it, so a transcript reads it whole
// once rather than on from where a count left off.
//
// What is read:
//   - user/message: a turn whose data.source.kind is "user" is what the user
//     typed; the other kinds (agent-instructions, runtime-context,
//     time-context, skill-catalog, repeat-tool-reminder) are dsh's own
//     context, folded as context rather than said by the user, as a Kimi
//     Code session's are.
//   - assistant/message: its blocks: reasoning as thinking, text as words,
//     tool-call as a call (name, arguments) with its model named.
//   - tool/result: what the call answered, its tool's name taken from the
//     toolCallId the call was made with.
//
// A fork's file opens with its source's events, up to "session/end-seed" said
// to be inherited (format 2 on), or while seq < seedLength (before it): they
// are the source's, which has its own file to be read from, so they are
// dropped the way dshCount drops them.

// dshSaidEvents is what a transcript is read off: the events worth
// decoding, so a batch of streamed chunks is passed over whole.
var dshSaidEvents = [][]byte{
	[]byte(`"user/message"`),
	[]byte(`"assistant/message"`),
	[]byte(`"tool/result"`),
	[]byte(`"session/end-seed"`),
}

// dshSaidEvent is one event line, the fields a transcript reads.
type dshSaidEvent struct {
	Type string `json:"type"`
	Seq  *int64 `json:"seq"`
	Time int64  `json:"time"`
	Data struct {
		Content   json.RawMessage `json:"content"`
		Inherited bool            `json:"inherited"`
		Source    struct {
			Kind string `json:"kind"`
		} `json:"source"`
		// a tool/result's, under message rather than data
		Message struct {
			ToolCallID string          `json:"toolCallId"`
			Content    json.RawMessage `json:"content"`
			Source     struct {
				Model string `json:"model"`
			} `json:"source"`
		} `json:"message"`
	} `json:"data"`
}

// dshTranscript tells add what a dsh session said, in the order of its file.
func dshTranscript(path string, add func(bool, Part) bool) error {
	r, err := dshOpen(path)
	if err != nil {
		return err
	}
	defer r.Close()
	return dshSaidOver(r, add)
}

// dshSaidOver reads the events of a session file already opened.
func dshSaidOver(r io.Reader, add func(bool, Part) bool) error {
	br := bufio.NewReaderSize(r, 64<<10)
	names := map[string]string{} // a tool call's name, by its id
	var head dshHead
	headed := false
	dropping := false // a fork's seed, its source's to read
	var seedLeft int64 = -1
	for {
		b, err := br.ReadBytes('\n')
		if b = bytes.TrimSpace(b); len(b) > 0 {
			if !headed {
				headed = true
				if json.Unmarshal(b, &head) != nil || head.Type != "session" {
					// not a session's file: nothing to say
					return nil
				}
				// format 2 on says where a fork's seed ends; before it,
				// the first seedLength events are the source's
				dropping = head.Version >= 2 && head.IsSeeded
				if head.Version < 2 {
					seedLeft = head.SeedLength
				}
			} else if dshSaidLine(b) {
				var e dshSaidEvent
				if json.Unmarshal(b, &e) == nil {
					if e.Type == "session/end-seed" {
						if e.Data.Inherited {
							dropping = false
						}
					} else if !dropping && !(seedLeft > 0 && e.Seq != nil && *e.Seq < seedLeft) {
						for _, p := range dshSaidParts(&e, names) {
							if !add(p.Role != "assistant", p) {
								return nil
							}
						}
					}
				}
			}
		}
		if err != nil {
			// the end, or a line not yet written whole: what was read is
			// what is said
			return nil
		}
	}
}

// dshSaidLine says whether a line holds an event a transcript reads.
func dshSaidLine(b []byte) bool {
	for _, w := range dshSaidEvents {
		if bytes.Contains(b, w) {
			return true
		}
	}
	return false
}

// dshSaidParts are what one event said.
func dshSaidParts(e *dshSaidEvent, names map[string]string) []Part {
	switch e.Type {
	case "user/message":
		texts := dshTexts(e.Data.Content)
		if len(texts) == 0 {
			return nil
		}
		out := make([]Part, 0, len(texts))
		typed := e.Data.Source.Kind == "user"
		for _, t := range texts {
			if typed {
				// a reminder dsh put in is context, as its words say
				out = append(out, textPart("user", t))
			} else {
				out = append(out, Part{Role: "user", Kind: "context", Text: t})
			}
		}
		return out
	case "assistant/message":
		m := e.Data.Message
		var blocks []struct {
			Type      string          `json:"type"`
			ID        string          `json:"id"`
			Text      string          `json:"text"`
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if json.Unmarshal(m.Content, &blocks) != nil {
			return nil
		}
		var out []Part
		for _, c := range blocks {
			switch c.Type {
			case "text":
				if strings.TrimSpace(c.Text) != "" {
					out = append(out, Part{Role: "assistant", Kind: "text", Text: c.Text, Model: m.Source.Model})
				}
			case "reasoning":
				if strings.TrimSpace(c.Text) != "" {
					out = append(out, Part{Role: "assistant", Kind: "thinking", Text: c.Text, Model: m.Source.Model})
				}
			case "tool-call":
				names[c.ID] = c.Name
				out = append(out, Part{Role: "assistant", Kind: "tool_use", Name: c.Name, Text: kimiArgs(c.Arguments), Model: m.Source.Model})
			}
		}
		return out
	case "tool/result":
		m := e.Data.Message
		return []Part{{Role: "tool", Kind: "tool_result", Name: names[m.ToolCallID], Text: resultText(m.Content)}}
	}
	return nil
}

// dshTexts are the words of a message's content blocks.
func dshTexts(content json.RawMessage) []string {
	var blocks []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if json.Unmarshal(content, &blocks) != nil {
		var s string
		if json.Unmarshal(content, &s) == nil && strings.TrimSpace(s) != "" {
			return []string{s}
		}
		return nil
	}
	var out []string
	for _, b := range blocks {
		if b.Type == "text" && strings.TrimSpace(b.Text) != "" {
			out = append(out, b.Text)
		}
	}
	return out
}
