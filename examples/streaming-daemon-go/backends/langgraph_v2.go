package backends

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"regexp"
	"sort"
	"strings"
	"time"
)

// streamLGBody handles LangGraph requests where the caller has pre-built the
// complete run envelope in LGBody. The daemon injects resolved file attachments
// into the message content and forwards the request.
func streamLGBody(ctx context.Context, conn net.Conn, handoff HandoffData, p *langgraphProfile) (int64, error) {
	backendStart := time.Now()

	// Set content format from profile for attachment serialization
	handoff.ContentFormat = p.contentFormat

	// Inject resolved file attachments into the body (passthrough if none).
	body, err := mergeAttachmentsIntoLGBody(handoff.LGBody, handoff.ResolvedAttachments, handoff.ResolvedImages, p.contentFormat)
	if err != nil {
		return 0, fmt.Errorf("merge attachments: %w", err)
	}

	reqURL := langgraphRunURL(p, handoff.ThreadID)

	if slog.Default().Enabled(ctx, slog.LevelDebug) {
		var pretty bytes.Buffer
		if json.Indent(&pretty, body, "", "  ") == nil {
			slog.Debug("langgraph v2 request body", "url", reqURL, "body", pretty.String())
		}
	}

	// Thread creation is lazy (only on 404); see doLangGraphRun.
	resp, err := doLangGraphRun(ctx, p, reqURL, body, handoff)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()

	return proxySSE(ctx, conn, resp.Body, "langgraph", backendStart)
}

// mergeAttachmentsIntoLGBody injects resolved file attachments into the last
// message of lg_body.input.messages. If there are no attachments, the body is
// returned unchanged with no allocations.
func mergeAttachmentsIntoLGBody(lgBody json.RawMessage, resolved map[string]ResolvedAttachment, images []ImageData, contentFormat string) ([]byte, error) {
	if len(resolved) == 0 && len(images) == 0 {
		return lgBody, nil
	}

	// Parse body → input → messages
	var body map[string]json.RawMessage
	if err := json.Unmarshal(lgBody, &body); err != nil {
		return nil, fmt.Errorf("parse lg_body: %w", err)
	}

	inputRaw, ok := body["input"]
	if !ok {
		slog.Warn("lg_body has no input field, skipping attachment injection")
		return lgBody, nil
	}

	var input map[string]json.RawMessage
	if err := json.Unmarshal(inputRaw, &input); err != nil {
		return nil, fmt.Errorf("parse lg_body.input: %w", err)
	}

	messagesRaw, ok := input["messages"]
	if !ok {
		slog.Warn("lg_body.input has no messages field, skipping attachment injection")
		return lgBody, nil
	}

	var messages []json.RawMessage
	if err := json.Unmarshal(messagesRaw, &messages); err != nil {
		return nil, fmt.Errorf("parse lg_body.input.messages: %w", err)
	}
	if len(messages) == 0 {
		return lgBody, nil
	}

	// Modify the last message's content field.
	var lastMsg map[string]json.RawMessage
	if err := json.Unmarshal(messages[len(messages)-1], &lastMsg); err != nil {
		return nil, fmt.Errorf("parse last message: %w", err)
	}

	contentRaw, ok := lastMsg["content"]
	if !ok {
		return lgBody, nil
	}

	var newContent []byte
	if len(contentRaw) > 0 && contentRaw[0] == '"' {
		// Content is a JSON string — extract it and run the standard attachment injector.
		var contentStr string
		if err := json.Unmarshal(contentRaw, &contentStr); err != nil {
			return nil, fmt.Errorf("parse message content: %w", err)
		}
		newContent = appendContentWithAttachments(nil, contentStr, resolved, images, contentFormat)
	} else if len(contentRaw) > 0 && contentRaw[0] == '[' {
		// Content is already an array (PHP pre-built multimodal). Prepend any
		// unreferenced binary attachments/images before the existing elements.
		newContent = prependAttachmentsToContentArray(contentRaw, resolved, images, contentFormat)
	} else {
		return lgBody, nil
	}

	// Re-marshal bottom-up.
	lastMsg["content"] = newContent
	newLastMsgBytes, err := json.Marshal(lastMsg)
	if err != nil {
		return nil, fmt.Errorf("re-marshal last message: %w", err)
	}
	messages[len(messages)-1] = newLastMsgBytes

	newMessagesBytes, err := json.Marshal(messages)
	if err != nil {
		return nil, fmt.Errorf("re-marshal messages: %w", err)
	}
	input["messages"] = newMessagesBytes

	newInputBytes, err := json.Marshal(input)
	if err != nil {
		return nil, fmt.Errorf("re-marshal input: %w", err)
	}
	body["input"] = newInputBytes

	return json.Marshal(body)
}

// prependAttachmentsToContentArray prepends unreferenced binary attachments and
// images to an existing JSON content array. Text attachments are appended as a
// trailing text part. Existing array elements are untouched.
func prependAttachmentsToContentArray(existingArray []byte, resolved map[string]ResolvedAttachment, images []ImageData, contentFormat string) []byte {
	if len(resolved) == 0 && len(images) == 0 {
		return existingArray
	}

	var prependParts []byte
	first := true

	appendBinaryPart := func(mimeType, base64Data string) {
		if !first {
			prependParts = append(prependParts, ',')
		}
		first = false
		if contentFormat == "anthropic" && !isImageMime(mimeType) {
			prependParts = append(prependParts, `{"type":"document","source":{"type":"base64","media_type":"`...)
			prependParts = appendJSONEscaped(prependParts, mimeType)
			prependParts = append(prependParts, `","data":"`...)
			prependParts = appendJSONEscaped(prependParts, base64Data)
			prependParts = append(prependParts, `"}}`...)
		} else {
			prependParts = append(prependParts, `{"type":"image_url","image_url":{"url":"data:`...)
			prependParts = appendJSONEscaped(prependParts, mimeType)
			prependParts = append(prependParts, `;base64,`...)
			prependParts = appendJSONEscaped(prependParts, base64Data)
			prependParts = append(prependParts, `"}}`...)
		}
	}

	for _, img := range images {
		mime := img.MimeType
		if mime == "" {
			mime = "image/jpeg"
		}
		appendBinaryPart(mime, img.Base64)
	}

	// Sort ref names for deterministic output (map iteration order is random).
	names := make([]string, 0, len(resolved))
	for name := range resolved {
		names = append(names, name)
	}
	sort.Strings(names)
	var textParts []byte
	for _, name := range names {
		att := resolved[name]
		if att.IsText {
			// Append text attachments as a trailing text part rather than silently dropping them.
			textParts = appendJSONEscaped(textParts, att.Text)
		} else {
			appendBinaryPart(att.MimeType, att.Base64)
		}
	}

	// Build result: '[' + prepend + [comma + inner if non-empty] + [trailing text part] + ']'
	// inner is the existing array's contents without the surrounding brackets and
	// without insignificant whitespace, so "[ ]" and "[\n]" are treated as empty
	// (otherwise a trailing comma would be emitted and the body would be invalid JSON).
	inner := bytes.TrimSpace(existingArray[1:])
	inner = bytes.TrimSpace(inner[:len(inner)-1]) // strip closing ']'
	arrayEmpty := len(inner) == 0

	var result []byte
	result = append(result, '[')
	result = append(result, prependParts...)

	if !arrayEmpty {
		if len(prependParts) > 0 {
			result = append(result, ',')
		}
		result = append(result, inner...)
	}

	if len(textParts) > 0 {
		if len(result) > 1 { // something already in the array
			result = append(result, ',')
		}
		result = append(result, `{"type":"text","text":"`...)
		result = append(result, textParts...)
		result = append(result, `"}`...)
	}

	result = append(result, ']')
	return result
}

func isImageMime(mimeType string) bool {
	return strings.HasPrefix(strings.ToLower(mimeType), "image/")
}

// replayFromStart is the Last-Event-ID LangGraph treats as "from the first stored event".
const replayFromStart = "-1"

// validLastEventID limits Last-Event-ID to what LangGraph stream ids look like
// (e.g. "1797533222098-0"), so a handoff cannot put arbitrary text in a header.
var validLastEventID = regexp.MustCompile(`^[0-9A-Za-z:_.-]{1,64}$`)

// langgraphJoinURL returns the join-stream endpoint for a run. The ids are path-escaped so
// they cannot change the path. cancel_on_disconnect=false is explicit: a client that leaves
// a rejoined stream must not cancel the run (LangGraph's default is not relied on).
func langgraphJoinURL(p *langgraphProfile, threadID, runID string) string {
	return fmt.Sprintf("%s/threads/%s/runs/%s/stream?cancel_on_disconnect=false",
		p.apiBase, url.PathEscape(threadID), url.PathEscape(runID))
}

// streamJoinRun relays the stream of a run that is already in progress (or just finished and
// still stored) to the client. It sends no body and creates nothing: unlike a run request it
// does not create the thread on a 404, because a missing thread or run means there is nothing
// to join and the caller should fall back to loading the saved thread.
//
// The response is proxied verbatim, so the client sees the same events a client that started
// the run saw, starting with the metadata event when replaying from the first event.
func streamJoinRun(ctx context.Context, conn net.Conn, handoff HandoffData, p *langgraphProfile) (int64, error) {
	backendStart := time.Now()

	if handoff.ThreadID == "" {
		return 0, fmt.Errorf("handoff data has run_id but no thread_id: a run can only be joined through its thread")
	}
	lastEventID := handoff.LastEventID
	if lastEventID == "" {
		lastEventID = replayFromStart
	}
	if !validLastEventID.MatchString(lastEventID) {
		return 0, fmt.Errorf("invalid last_event_id: expected a LangGraph stream id such as 1797533222098-0, or empty to replay from the start")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, langgraphJoinURL(p, handoff.ThreadID, handoff.RunID), nil)
	if err != nil {
		return 0, fmt.Errorf("build LangGraph join request: %w", err)
	}
	req.Header.Set("X-Api-Key", p.apiKey)
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("Last-Event-ID", lastEventID)

	RecordBackendRequest("langgraph")
	resp, err := p.httpClient.Do(req)
	if err != nil {
		RecordBackendError("langgraph")
		return 0, fmt.Errorf("LangGraph join request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		RecordBackendError("langgraph")
		bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return 0, fmt.Errorf("LangGraph join returned %d (the run may not exist or its stored stream may have expired): %s", resp.StatusCode, string(bodyBytes))
	}

	return proxySSE(ctx, conn, resp.Body, "langgraph", backendStart)
}
