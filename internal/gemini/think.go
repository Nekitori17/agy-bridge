package gemini

import "strings"

const (
	thinkOpen  = "<" + "think" + ">"
	thinkClose = "<" + "/" + "think" + ">"
)

// StripThink removes think blocks from a complete string.
func StripThink(s string) string {
	visible, _ := SplitThink(s)
	return visible
}

// SplitThink separates a complete string into visible text and thinking text.
func SplitThink(s string) (visible, thought string) {
	var v, th strings.Builder
	for {
		i := strings.Index(s, thinkOpen)
		if i < 0 {
			v.WriteString(s)
			return v.String(), th.String()
		}
		v.WriteString(s[:i])
		rest := s[i+len(thinkOpen):]
		j := strings.Index(rest, thinkClose)
		if j < 0 {
			th.WriteString(rest)
			return v.String(), th.String()
		}
		th.WriteString(rest[:j])
		s = rest[j+len(thinkClose):]
	}
}

// ThinkFilter splits a streamed content feed into visible text and thinking
// text, buffering partial tags across chunks.
type ThinkFilter struct {
	inThink bool
	buf     string
}

// NewThinkFilter returns an empty filter.
func NewThinkFilter() *ThinkFilter { return &ThinkFilter{} }

// Write consumes one delta and returns text safe to emit as visible and thought.
func (f *ThinkFilter) Write(chunk string) (visible, thought string) {
	if chunk == "" {
		return "", ""
	}
	f.buf += chunk

	var v, th strings.Builder
	for {
		if !f.inThink {
			i := strings.Index(f.buf, thinkOpen)
			if i < 0 {
				hold := partialSuffix(f.buf, thinkOpen)
				v.WriteString(f.buf[:len(f.buf)-hold])
				f.buf = f.buf[len(f.buf)-hold:]
				return v.String(), th.String()
			}
			v.WriteString(f.buf[:i])
			f.buf = f.buf[i+len(thinkOpen):]
			f.inThink = true
			continue
		}

		j := strings.Index(f.buf, thinkClose)
		if j < 0 {
			hold := partialSuffix(f.buf, thinkClose)
			if len(f.buf) > hold {
				th.WriteString(f.buf[:len(f.buf)-hold])
			}
			f.buf = f.buf[len(f.buf)-hold:]
			return v.String(), th.String()
		}
		th.WriteString(f.buf[:j])
		f.buf = f.buf[j+len(thinkClose):]
		f.inThink = false
	}
}

// Flush returns any remaining buffered text once the stream ends.
func (f *ThinkFilter) Flush() (visible, thought string) {
	rest := f.buf
	f.buf = ""
	if f.inThink {
		f.inThink = false
		return "", rest
	}
	return rest, ""
}

// SplitInlineParts splits inline <think> tags out of non-thought text parts.
func SplitInlineParts(tf *ThinkFilter, parts []Part, dropThoughts bool) []Part {
	out := make([]Part, 0, len(parts))
	for _, p := range parts {
		if p.Text != "" && !p.Thought {
			visible, thought := tf.Write(p.Text)
			if thought != "" && !dropThoughts {
				out = append(out, Part{Text: thought, Thought: true})
			}
			if visible != "" {
				p.Text = visible
				out = append(out, p)
			}
			continue
		}
		if p.Thought && dropThoughts {
			continue
		}
		out = append(out, p)
	}
	return out
}

func partialSuffix(s, tag string) int {
	max := len(tag) - 1
	if len(s) < max {
		max = len(s)
	}
	for n := max; n > 0; n-- {
		if strings.HasSuffix(s, tag[:n]) {
			return n
		}
	}
	return 0
}
