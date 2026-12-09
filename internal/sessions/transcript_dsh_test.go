package sessions

import (
	"os"
	"path/filepath"
	"testing"
)

// dshSaidFile writes a session file holding lines (the header first) in the
// folder layout dsh uses, and gives its path.
func dshSaidFile(t *testing.T, home, id, head string, lines ...string) string {
	t.Helper()
	dir := filepath.Join(home, "sessions", dshProjD, id)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "session.v4.jsonl.zstd")
	if err := os.WriteFile(path, dshFrames(t, append([]string{head}, lines...)...), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestHasDshTranscript(t *testing.T) {
	if !HasTranscript("dsh") {
		t.Fatal("a dsh session's conversation can't be read")
	}
}

func TestDshTranscript(t *testing.T) {
	home := filepath.Join(t.TempDir(), "dsh")
	t.Setenv("DSH_HOME", home)
	head := `{"type":"session","version":4,"id":"` + dshO + `","createdAt":1790503300000,"cwd":"` + dshCwd + `","isSeeded":false,"delegationDepth":0}`
	path := dshSaidFile(t, home, dshO, head,
		`{"type":"user/message","seq":1,"time":1790503201000,"data":{"content":[{"type":"text","text":"Tidy the build script"}],"source":{"kind":"user"},"role":"user"}}`,
		`{"type":"user/message","seq":2,"time":1790503201001,"data":{"content":[{"type":"text","text":"Today is 2026-12-07"}],"source":{"kind":"runtime-context"},"role":"user"}}`,
		`{"type":"assistant/message","seq":3,"time":1790503260000,"data":{"message":{"role":"assistant","source":{"model":"deepseek-v4-pro"},"content":[{"type":"reasoning","text":"Look at the script first"},{"type":"text","text":"I fixed it"},{"type":"tool-call","id":"call-1","name":"bash","arguments":"{\"cmd\":\"ls\"}"}]},"usage":{"inputTokens":100,"outputTokens":20}}}`,
		`{"type":"tool/result","seq":4,"time":1790503261000,"data":{"turn":1,"step":1,"message":{"role":"tool","source":{"kind":"tool","callId":"call-1"},"toolCallId":"call-1","content":[{"type":"text","text":"a.sh b.sh"}]}}}`,
		`{"type":"chunk","seq":5,"data":{"delta":"passed over"}}`,
	)
	tr, err := TranscriptOf(Session{Agent: "dsh", ID: dshO, Path: path})
	if err != nil {
		t.Fatal(err)
	}
	want := []struct{ role, kind, name, text, model string }{
		{"user", "text", "", "Tidy the build script", ""},
		{"user", "context", "", "Today is 2026-12-07", ""},
		{"assistant", "thinking", "", "Look at the script first", "deepseek-v4-pro"},
		{"assistant", "text", "", "I fixed it", "deepseek-v4-pro"},
		{"assistant", "tool_use", "bash", "{\n  \"cmd\": \"ls\"\n}", "deepseek-v4-pro"},
		{"tool", "tool_result", "bash", "a.sh b.sh", ""},
	}
	if len(tr.Parts) != len(want) {
		t.Fatalf("%d parts, want %d: %+v", len(tr.Parts), len(want), tr.Parts)
	}
	for i, w := range want {
		p := tr.Parts[i]
		if p.Role != w.role || p.Kind != w.kind || p.Name != w.name || p.Text != w.text || p.Model != w.model {
			t.Errorf("part %d is %+v, want %+v", i, p, w)
		}
	}
}

func TestDshTranscriptDropsAForkSeed(t *testing.T) {
	home := filepath.Join(t.TempDir(), "dsh")
	t.Setenv("DSH_HOME", home)
	head := `{"type":"session","version":4,"id":"` + dshO + `","createdAt":1790503300000,"cwd":"` + dshCwd + `","isSeeded":true,"delegationDepth":0}`
	path := dshSaidFile(t, home, dshO, head,
		`{"type":"user/message","seq":1,"time":1790503201000,"data":{"content":[{"type":"text","text":"What the source session said"}],"source":{"kind":"user"}}}`,
		`{"type":"session/end-seed","seq":2,"time":1790503202000,"data":{"inherited":true}}`,
		`{"type":"user/message","seq":3,"time":1790503203000,"data":{"content":[{"type":"text","text":"Said after the fork"}],"source":{"kind":"user"}}}`,
	)
	tr, err := TranscriptOf(Session{Agent: "dsh", ID: dshO, Path: path})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Parts) != 1 || tr.Parts[0].Text != "Said after the fork" {
		t.Fatalf("the seed wasn't dropped: %+v", tr.Parts)
	}
}

func TestDshTranscriptDropsASeedBySeqBeforeFormat2(t *testing.T) {
	home := filepath.Join(t.TempDir(), "dsh")
	t.Setenv("DSH_HOME", home)
	head := `{"type":"session","version":1,"id":"` + dshO + `","createdAt":1790503300000,"cwd":"` + dshCwd + `","isSeeded":true,"seedLength":2,"delegationDepth":0}`
	path := dshSaidFile(t, home, dshO, head,
		`{"type":"user/message","seq":1,"time":1790503201000,"data":{"content":[{"type":"text","text":"What the source session said"}],"source":{"kind":"user"}}}`,
		`{"type":"user/message","seq":2,"time":1790503203000,"data":{"content":[{"type":"text","text":"Said after the fork"}],"source":{"kind":"user"}}}`,
	)
	tr, err := TranscriptOf(Session{Agent: "dsh", ID: dshO, Path: path})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Parts) != 1 || tr.Parts[0].Text != "Said after the fork" {
		t.Fatalf("the seed wasn't dropped: %+v", tr.Parts)
	}
}

func TestDshTranscriptOnAFileThatIsNotASession(t *testing.T) {
	home := filepath.Join(t.TempDir(), "dsh")
	t.Setenv("DSH_HOME", home)
	path := dshSaidFile(t, home, dshO, `{"type":"not-a-session"}`,
		`{"type":"user/message","seq":1,"data":{"content":[{"type":"text","text":"never read"}],"source":{"kind":"user"}}}`)
	tr, err := TranscriptOf(Session{Agent: "dsh", ID: dshO, Path: path})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Parts) != 0 {
		t.Fatalf("read a file that isn't a session: %+v", tr.Parts)
	}
}
