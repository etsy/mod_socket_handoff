package backends

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// ---- mergeAttachmentsIntoLGBody ----

func TestMergeAttachmentsIntoLGBody(t *testing.T) {
	t.Run("no attachments passthrough", func(t *testing.T) {
		body := json.RawMessage(`{"assistant_id":"agent","input":{"messages":[{"type":"human","content":"hello"}]},"stream_mode":["custom"]}`)
		got, err := mergeAttachmentsIntoLGBody(body, nil, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(got, body) {
			t.Errorf("expected passthrough: got %s", got)
		}
	})

	t.Run("string content + resolved image openai", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"describe this"}]}}`)
		resolved := map[string]ResolvedAttachment{}
		images := []ImageData{{Base64: "aW1nZGF0YQ==", MimeType: "image/png"}}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, images, "openai")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, `"image_url"`) {
			t.Errorf("expected image_url in output: %s", s)
		}
		if !strings.Contains(s, "describe this") {
			t.Errorf("original text lost: %s", s)
		}
	})

	t.Run("string content + text attachment inlined", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"context: {doc}"}]}}`)
		resolved := map[string]ResolvedAttachment{
			"doc": {MimeType: "text/plain", IsText: true, Text: "some document text"},
		}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, "some document text") {
			t.Errorf("text attachment not inlined: %s", s)
		}
	})

	t.Run("string content + binary attachment openai", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"see {img}"}]}}`)
		resolved := map[string]ResolvedAttachment{
			"img": {MimeType: "image/jpeg", IsText: false, Base64: "aW1nZGF0YQ=="},
		}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, `"image_url"`) {
			t.Errorf("expected image_url content part: %s", s)
		}
	})

	t.Run("string content + binary attachment anthropic document", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"review {pdf}"}]}}`)
		resolved := map[string]ResolvedAttachment{
			"pdf": {MimeType: "application/pdf", IsText: false, Base64: "cGRmZGF0YQ=="},
		}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "anthropic")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, `"document"`) {
			t.Errorf("expected document content part: %s", s)
		}
	})

	t.Run("array content unreferenced image prepended", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":[{"type":"text","text":"hello"}]}]}}`)
		images := []ImageData{{Base64: "aW1n", MimeType: "image/png"}}
		got, err := mergeAttachmentsIntoLGBody(body, nil, images, "openai")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, `"image_url"`) {
			t.Errorf("expected image_url prepended: %s", s)
		}
		// Existing text element must still be present
		if !strings.Contains(s, `"hello"`) {
			t.Errorf("existing text element missing: %s", s)
		}
		// Image must come before text in the array
		imageIdx := strings.Index(s, "image_url")
		textIdx := strings.Index(s, `"hello"`)
		if imageIdx > textIdx {
			t.Errorf("image_url should precede text: %s", s)
		}
	})

	t.Run("earlier messages not modified", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"first"},{"type":"human","content":"second"}]}}`)
		images := []ImageData{{Base64: "aW1n", MimeType: "image/jpeg"}}
		got, err := mergeAttachmentsIntoLGBody(body, nil, images, "openai")
		if err != nil {
			t.Fatal(err)
		}
		// Unmarshal and inspect messages directly rather than counting substrings.
		var result struct {
			Input struct {
				Messages []struct {
					Content json.RawMessage `json:"content"`
				} `json:"messages"`
			} `json:"input"`
		}
		if err := json.Unmarshal(got, &result); err != nil {
			t.Fatalf("unmarshal result: %v", err)
		}
		if len(result.Input.Messages) != 2 {
			t.Fatalf("expected 2 messages, got %d", len(result.Input.Messages))
		}
		// First message must still be a plain string.
		if result.Input.Messages[0].Content[0] != '"' {
			t.Errorf("first message content should still be a string, got: %s", result.Input.Messages[0].Content)
		}
		// Last message must be a content array.
		if result.Input.Messages[1].Content[0] != '[' {
			t.Errorf("last message content should be an array, got: %s", result.Input.Messages[1].Content)
		}
	})

	t.Run("empty array content + image produces valid JSON array", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":[]}]}}`)
		images := []ImageData{{Base64: "aW1n", MimeType: "image/png"}}
		got, err := mergeAttachmentsIntoLGBody(body, nil, images, "openai")
		if err != nil {
			t.Fatal(err)
		}
		// Must be valid JSON (no trailing comma)
		var v any
		if err := json.Unmarshal(got, &v); err != nil {
			t.Errorf("result is not valid JSON: %v\nbody: %s", err, got)
		}
		if !strings.Contains(string(got), `"image_url"`) {
			t.Errorf("expected image_url in output: %s", got)
		}
	})

	t.Run("text attachment in array mode appended as text part", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":[{"type":"text","text":"hello"}]}]}}`)
		resolved := map[string]ResolvedAttachment{
			"doc": {MimeType: "text/plain", IsText: true, Text: "appended text"},
		}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if !strings.Contains(s, "appended text") {
			t.Errorf("text attachment content missing from output: %s", s)
		}
		var v any
		if err := json.Unmarshal(got, &v); err != nil {
			t.Errorf("result is not valid JSON: %v", err)
		}
	})

	t.Run("multiple binary attachments in array mode have deterministic order", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":[{"type":"text","text":"hi"}]}]}}`)
		resolved := map[string]ResolvedAttachment{
			"zzz": {MimeType: "image/png", IsText: false, Base64: "enp6"},
			"aaa": {MimeType: "image/png", IsText: false, Base64: "YWFh"},
			"mmm": {MimeType: "image/png", IsText: false, Base64: "bW1t"},
		}
		first, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		second, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "openai")
		if err != nil {
			t.Fatal(err)
		}
		if string(first) != string(second) {
			t.Errorf("output is non-deterministic:\nfirst:  %s\nsecond: %s", first, second)
		}
		// aaa sorts before mmm before zzz, so base64 values should appear in that order
		s := string(first)
		aaaIdx := strings.Index(s, "YWFh")
		mmmIdx := strings.Index(s, "bW1t")
		zzzIdx := strings.Index(s, "enp6")
		if !(aaaIdx < mmmIdx && mmmIdx < zzzIdx) {
			t.Errorf("attachments not in sorted order: aaa@%d mmm@%d zzz@%d in: %s", aaaIdx, mmmIdx, zzzIdx, s)
		}
	})

	t.Run("uppercase MIME type treated as image not document", func(t *testing.T) {
		body := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"look"}]}}`)
		resolved := map[string]ResolvedAttachment{
			"img": {MimeType: "image/PNG", IsText: false, Base64: "aW1n"},
		}
		got, err := mergeAttachmentsIntoLGBody(body, resolved, nil, "anthropic")
		if err != nil {
			t.Fatal(err)
		}
		s := string(got)
		if strings.Contains(s, `"document"`) {
			t.Errorf("image/PNG should produce image_url not document: %s", s)
		}
		if !strings.Contains(s, `"image_url"`) {
			t.Errorf("expected image_url for image/PNG: %s", s)
		}
	})
}

// ---- streamLGBody integration ----

func setupLGBodyTest(t *testing.T, handler http.HandlerFunc) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)

	origDefault := langgraphDefault
	origProfiles := langgraphProfiles
	langgraphDefault = &langgraphProfile{
		apiBase:     srv.URL,
		apiKey:      "test-key",
		assistantID: "agent",
		streamMode:  "messages-tuple",
		httpClient:  srv.Client(),
	}
	langgraphProfiles = make(map[string]*langgraphProfile)
	t.Cleanup(func() {
		langgraphDefault = origDefault
		langgraphProfiles = origProfiles
	})
}

func runStreamLGBody(t *testing.T, handoff HandoffData) (string, error) {
	t.Helper()
	clientConn, serverConn := net.Pipe()
	defer clientConn.Close()
	defer serverConn.Close()

	var received bytes.Buffer
	done := make(chan error, 1)
	go func() {
		_, err := io.Copy(&received, clientConn)
		done <- err
	}()

	lg := &LangGraph{}
	_, err := lg.Stream(context.Background(), serverConn, handoff)
	serverConn.Close()
	<-done
	return received.String(), err
}

func TestStreamLGBodyProxy(t *testing.T) {
	ssePayload := "event: messages\ndata: [{\"content\":\"hi\"}]\n\nevent: end\ndata: null\n\n"

	t.Run("body forwarded verbatim no thread", func(t *testing.T) {
		var capturedPath string
		var capturedBody []byte
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			capturedPath = r.URL.Path
			capturedBody, _ = io.ReadAll(r.Body)
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(ssePayload))
		})

		lgBody := json.RawMessage(`{"assistant_id":"agent","input":{"messages":[{"type":"human","content":"hello"}]},"stream_mode":["custom"]}`)
		result, err := runStreamLGBody(t, HandoffData{LGBody: lgBody})
		if err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if capturedPath != "/runs/stream" {
			t.Errorf("path = %q, want /runs/stream", capturedPath)
		}
		if !bytes.Equal(capturedBody, lgBody) {
			t.Errorf("body not forwarded verbatim:\ngot:  %s\nwant: %s", capturedBody, lgBody)
		}
		if result != ssePayload {
			t.Errorf("SSE not proxied correctly:\ngot:  %q\nwant: %q", result, ssePayload)
		}
	})

	t.Run("thread_id routes to stateful endpoint and creates thread lazily on 404", func(t *testing.T) {
		var paths []string
		threadExists := false
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			paths = append(paths, r.URL.Path)
			if r.URL.Path == "/threads" {
				threadExists = true
				w.WriteHeader(http.StatusOK)
				return
			}
			if !threadExists {
				http.Error(w, "not found", http.StatusNotFound)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(ssePayload))
		})

		lgBody := json.RawMessage(`{"assistant_id":"agent","input":{"messages":[{"type":"human","content":"hi"}]}}`)
		result, err := runStreamLGBody(t, HandoffData{LGBody: lgBody, ThreadID: "thread-xyz"})
		if err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		want := []string{"/threads/thread-xyz/runs/stream", "/threads", "/threads/thread-xyz/runs/stream"}
		if len(paths) != len(want) {
			t.Fatalf("request paths = %v, want %v", paths, want)
		}
		for i := range want {
			if paths[i] != want[i] {
				t.Errorf("request %d = %q, want %q", i, paths[i], want[i])
			}
		}
		if result != ssePayload {
			t.Errorf("SSE not proxied after retry:\ngot:  %q\nwant: %q", result, ssePayload)
		}
	})

	t.Run("existing thread streams without a create round-trip", func(t *testing.T) {
		var paths []string
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			paths = append(paths, r.URL.Path)
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(ssePayload))
		})

		lgBody := json.RawMessage(`{"assistant_id":"agent","input":{"messages":[{"type":"human","content":"hi"}]}}`)
		if _, err := runStreamLGBody(t, HandoffData{LGBody: lgBody, ThreadID: "thread-xyz"}); err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if len(paths) != 1 || paths[0] != "/threads/thread-xyz/runs/stream" {
			t.Errorf("request paths = %v, want only the stream endpoint", paths)
		}
	})

	t.Run("context canceled", func(t *testing.T) {
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte("event: start\ndata: {}\n\n"))
		})

		ctx, cancel := context.WithCancel(context.Background())
		cancel()

		lgBody := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"hi"}]}}`)
		clientConn, serverConn := net.Pipe()
		defer clientConn.Close()
		defer serverConn.Close()

		go io.Copy(io.Discard, clientConn)

		lg := &LangGraph{}
		_, err := lg.Stream(ctx, serverConn, HandoffData{LGBody: lgBody})
		if err == nil {
			t.Error("expected error for canceled context")
		}
	})

	t.Run("SSE chunks proxied correctly", func(t *testing.T) {
		multiChunk := strings.Repeat("event: data\ndata: chunk\n\n", 5)
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(multiChunk))
		})

		lgBody := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"hi"}]}}`)
		result, err := runStreamLGBody(t, HandoffData{LGBody: lgBody})
		if err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if result != multiChunk {
			t.Errorf("chunks not proxied correctly:\ngot:  %q\nwant: %q", result, multiChunk)
		}
	})

	t.Run("malformed SSE proxied transparently", func(t *testing.T) {
		malformed := "not valid SSE\nstill forwarded\n"
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(malformed))
		})

		lgBody := json.RawMessage(`{"input":{"messages":[{"type":"human","content":"hi"}]}}`)
		result, err := runStreamLGBody(t, HandoffData{LGBody: lgBody})
		if err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if result != malformed {
			t.Errorf("malformed SSE not passed through: got %q, want %q", result, malformed)
		}
	})
}

func TestStreamJoinRun(t *testing.T) {
	ssePayload := "id: 1797533222098-0\nevent: metadata\ndata: {\"run_id\":\"run-1\",\"attempt\":1}\n\n" +
		"id: 1797533222099-0\nevent: custom\ndata: {\"status\":\"Thinking\"}\n\n"

	t.Run("joins the run and relays its stream, replaying from the start by default", func(t *testing.T) {
		var method, path, rawQuery, apiKey, accept, lastEventID string
		var bodyLen int64
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			method, path, rawQuery = r.Method, r.URL.Path, r.URL.RawQuery
			apiKey, accept, lastEventID = r.Header.Get("X-Api-Key"), r.Header.Get("Accept"), r.Header.Get("Last-Event-ID")
			bodyLen = r.ContentLength
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			w.Write([]byte(ssePayload))
		})

		result, err := runStreamLGBody(t, HandoffData{ThreadID: "thread-1", RunID: "run-1"})
		if err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if method != http.MethodGet {
			t.Errorf("method = %q, want GET", method)
		}
		if path != "/threads/thread-1/runs/run-1/stream" {
			t.Errorf("path = %q", path)
		}
		if rawQuery != "cancel_on_disconnect=false" {
			t.Errorf("query = %q, want cancel_on_disconnect=false", rawQuery)
		}
		if apiKey != "test-key" {
			t.Errorf("X-Api-Key = %q", apiKey)
		}
		if accept != "text/event-stream" {
			t.Errorf("Accept = %q", accept)
		}
		if lastEventID != "-1" {
			t.Errorf("Last-Event-ID = %q, want -1 (replay from the first event)", lastEventID)
		}
		if bodyLen > 0 {
			t.Errorf("join sent a body of %d bytes", bodyLen)
		}
		if result != ssePayload {
			t.Errorf("SSE not proxied verbatim:\ngot:  %q\nwant: %q", result, ssePayload)
		}
	})

	t.Run("resumes after the given event id", func(t *testing.T) {
		var lastEventID string
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			lastEventID = r.Header.Get("Last-Event-ID")
			w.WriteHeader(http.StatusOK)
		})

		if _, err := runStreamLGBody(t, HandoffData{ThreadID: "t", RunID: "r", LastEventID: "1797533222098-0"}); err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		if lastEventID != "1797533222098-0" {
			t.Errorf("Last-Event-ID = %q", lastEventID)
		}
	})

	t.Run("path-escapes the ids", func(t *testing.T) {
		var rawPath string
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			rawPath = r.URL.EscapedPath()
			w.WriteHeader(http.StatusOK)
		})

		if _, err := runStreamLGBody(t, HandoffData{ThreadID: "t/../x", RunID: "r/../../y"}); err != nil {
			t.Fatalf("Stream() error: %v", err)
		}
		want := "/threads/t%2F..%2Fx/runs/r%2F..%2F..%2Fy/stream"
		if rawPath != want {
			t.Errorf("escaped path = %q, want %q", rawPath, want)
		}
	})

	t.Run("rejects a last_event_id that is not a stream id without calling LangGraph", func(t *testing.T) {
		called := false
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) { called = true })

		for _, bad := range []string{"1\r\nX-Evil: 1", "a b", strings.Repeat("1", 65), "id;drop"} {
			if _, err := runStreamLGBody(t, HandoffData{ThreadID: "t", RunID: "r", LastEventID: bad}); err == nil {
				t.Errorf("last_event_id %q was accepted", bad)
			}
		}
		if called {
			t.Error("LangGraph was called for an invalid last_event_id")
		}
	})

	t.Run("requires a thread id", func(t *testing.T) {
		called := false
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) { called = true })

		if _, err := runStreamLGBody(t, HandoffData{RunID: "r"}); err == nil {
			t.Error("expected an error without thread_id")
		}
		if called {
			t.Error("LangGraph was called without a thread_id")
		}
	})

	t.Run("refuses run_id together with lg_body", func(t *testing.T) {
		called := false
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) { called = true })

		_, err := runStreamLGBody(t, HandoffData{ThreadID: "t", RunID: "r", LGBody: json.RawMessage(`{"assistant_id":"a"}`)})
		if err == nil {
			t.Error("expected an error when both run_id and lg_body are set")
		}
		if called {
			t.Error("LangGraph was called when run_id and lg_body were both set")
		}
	})

	t.Run("a missing run is an error and the thread is not created", func(t *testing.T) {
		var requests []string
		setupLGBodyTest(t, func(w http.ResponseWriter, r *http.Request) {
			requests = append(requests, r.Method+" "+r.URL.Path)
			w.WriteHeader(http.StatusNotFound)
			w.Write([]byte(`{"detail":"Run not found"}`))
		})

		result, err := runStreamLGBody(t, HandoffData{ThreadID: "t", RunID: "gone"})
		if err == nil || !strings.Contains(err.Error(), "404") {
			t.Errorf("error = %v, want one that mentions 404", err)
		}
		if result != "" {
			t.Errorf("nothing should reach the client, got %q", result)
		}
		if len(requests) != 1 {
			t.Errorf("requests = %v, want exactly one join (no thread creation or retry)", requests)
		}
	})
}
