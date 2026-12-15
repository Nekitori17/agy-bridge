package gemini

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

var protoTypeNames = map[int64]string{
	1: "string",
	2: "number",
	3: "integer",
	4: "boolean",
	5: "array",
	6: "object",
	7: "null",
}

var upperTypeNames = map[string]string{
	"STRING":  "string",
	"NUMBER":  "number",
	"INTEGER": "integer",
	"BOOLEAN": "boolean",
	"ARRAY":   "array",
	"OBJECT":  "object",
	"NULL":    "null",
}

var (
	intConstraintKeys  = []string{"minItems", "maxItems", "minLength", "maxLength", "minProperties", "maxProperties"}
	subschemaMapKeys   = []string{"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
	subschemaValueKeys = []string{"additionalProperties", "contains", "not", "if", "then", "else", "propertyNames", "unevaluatedProperties", "unevaluatedItems"}
	subschemaArrayKeys = []string{"anyOf", "oneOf", "allOf", "prefixItems"}
	nilCleanupKeys     = []string{"required", "enum", "anyOf", "oneOf", "allOf", "prefixItems", "properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies", "additionalProperties", "items", "not", "if", "then", "else"}
)

// NormalizeSchema converts Gemini/Protobuf Schema payloads into standard JSON Schema.
func NormalizeSchema(raw json.RawMessage) json.RawMessage {
	return normalizeSchema(raw, false)
}

// NormalizeToolSchema normalizes a top-level tool schema and guarantees an
// OpenAI-compatible object root ("type":"object" and "properties":{}).
func NormalizeToolSchema(raw json.RawMessage) json.RawMessage {
	return normalizeSchema(raw, true)
}

func normalizeSchema(raw json.RawMessage, forceObjectRoot bool) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		if forceObjectRoot {
			return json.RawMessage(`{"type":"object","properties":{}}`)
		}
		return raw
	}

	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	var root map[string]any
	if err := dec.Decode(&root); err != nil || root == nil {
		if forceObjectRoot {
			return json.RawMessage(`{"type":"object","properties":{}}`)
		}
		return raw
	}

	normalizeSchemaNode(root)
	if forceObjectRoot {
		// OpenAI function parameters require root "type" to be strictly "object".
		if root["type"] != "object" {
			root["type"] = "object"
		}
		if root["properties"] == nil {
			root["properties"] = map[string]any{}
		}
	}

	out, err := json.Marshal(root)
	if err != nil {
		return raw
	}
	return out
}

func normalizeSchemaNode(m map[string]any) {
	delete(m, "propertyOrdering")
	if rawType, ok := m["type"]; ok {
		if norm, keep := normalizeTypeValue(rawType); keep {
			m["type"] = norm
		} else {
			delete(m, "type")
		}
	}
	if nullable, ok := m["nullable"].(bool); ok {
		delete(m, "nullable")
		if nullable {
			switch t := m["type"].(type) {
			case string:
				if t != "" && t != "null" {
					m["type"] = []any{t, "null"}
				}
			case []any:
				if !hasJSONType(t, "null") {
					m["type"] = append(t, "null")
				}
			}
		}
	}
	if fmtVal, ok := m["format"].(string); ok && strings.EqualFold(strings.TrimSpace(fmtVal), "enum") {
		delete(m, "format")
	}
	for _, k := range nilCleanupKeys {
		if v, exists := m[k]; exists && v == nil {
			delete(m, k)
		}
	}
	if enumArr, ok := m["enum"].([]any); ok && len(enumArr) == 0 {
		delete(m, "enum")
	}
	if hasJSONType(m["type"], "object") && m["properties"] == nil {
		m["properties"] = map[string]any{}
	}
	if hasJSONType(m["type"], "array") && m["items"] == nil {
		m["items"] = map[string]any{}
	}

	for _, k := range intConstraintKeys {
		if s, ok := m[k].(string); ok {
			if n, err := strconv.ParseInt(s, 10, 64); err == nil {
				m[k] = n
			}
		}
	}

	for _, k := range subschemaMapKeys {
		if sub, ok := m[k].(map[string]any); ok {
			for propName, v := range sub {
				if v == nil {
					delete(sub, propName)
					continue
				}
				if child, ok := v.(map[string]any); ok {
					normalizeSchemaNode(child)
				}
			}
		}
	}

	switch items := m["items"].(type) {
	case map[string]any:
		normalizeSchemaNode(items)
	case []any:
		for _, el := range items {
			if child, ok := el.(map[string]any); ok {
				normalizeSchemaNode(child)
			}
		}
	}

	for _, k := range subschemaValueKeys {
		if child, ok := m[k].(map[string]any); ok {
			normalizeSchemaNode(child)
		}
	}

	for _, k := range subschemaArrayKeys {
		if arr, ok := m[k].([]any); ok {
			filtered := arr[:0]
			for _, el := range arr {
				if el == nil {
					continue
				}
				if child, ok := el.(map[string]any); ok {
					normalizeSchemaNode(child)
				}
				filtered = append(filtered, el)
			}
			if len(filtered) == 0 {
				delete(m, k)
			} else {
				m[k] = filtered
			}
		}
	}
}

func hasJSONType(raw any, target string) bool {
	switch t := raw.(type) {
	case string:
		return t == target
	case []any:
		for _, item := range t {
			if s, ok := item.(string); ok && s == target {
				return true
			}
		}
	}
	return false
}

func normalizeTypeValue(v any) (any, bool) {
	switch t := v.(type) {
	case json.Number:
		if n, err := t.Int64(); err == nil {
			if name, ok := protoTypeNames[n]; ok {
				return name, true
			}
			if n == 0 {
				return nil, false
			}
		}
		return v, true
	case float64:
		n := int64(t)
		if name, ok := protoTypeNames[n]; ok {
			return name, true
		}
		if n == 0 {
			return nil, false
		}
		return v, true
	case string:
		upper := strings.ToUpper(strings.TrimSpace(t))
		if upper == "TYPE_UNSPECIFIED" || upper == "" {
			return nil, false
		}
		if name, ok := upperTypeNames[upper]; ok {
			return name, true
		}
		return t, true
	case []any:
		out := make([]any, 0, len(t))
		for _, item := range t {
			if norm, keep := normalizeTypeValue(item); keep {
				out = append(out, norm)
			}
		}
		if len(out) == 0 {
			return nil, false
		}
		return out, true
	default:
		return v, true
	}
}
