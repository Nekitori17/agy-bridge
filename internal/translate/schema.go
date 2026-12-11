package translate

import (
	"bytes"
	"encoding/json"
	"strconv"
	"strings"
)

// protoTypeNames maps google.ai.generativelanguage.v1beta.Type enum numbers
// (and their uppercase names) to JSON Schema primitive type names.
var protoTypeNames = map[int64]string{
	1: "string",
	2: "number",
	3: "integer",
	4: "boolean",
	5: "array",
	6: "object",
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

// intConstraintKeys are JSON Schema integer keywords that protojson serializes
// as strings because they are int64 in Gemini's Schema message.
var intConstraintKeys = []string{
	"minItems", "maxItems",
	"minLength", "maxLength",
	"minProperties", "maxProperties",
}

// subschemaMapKeys hold maps whose values (when JSON objects) are child Schema objects.
var subschemaMapKeys = []string{
	"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies",
}

// subschemaValueKeys hold a single child Schema (or boolean for some keywords).
var subschemaValueKeys = []string{
	"additionalProperties", "contains", "not", "if", "then", "else",
	"propertyNames", "unevaluatedProperties", "unevaluatedItems",
}

// subschemaArrayKeys hold slices of child Schema objects.
var subschemaArrayKeys = []string{
	"anyOf", "oneOf", "allOf", "prefixItems",
}

// NormalizeSchema converts Gemini/Protobuf Schema payloads (such as integer
// Type enum values 1..6, uppercase type names, and stringified int64 bounds)
// into standard JSON Schema for OpenAI-compatible upstreams.
func NormalizeSchema(raw json.RawMessage) json.RawMessage {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 {
		return raw
	}

	dec := json.NewDecoder(bytes.NewReader(trimmed))
	dec.UseNumber()
	var root map[string]any
	if err := dec.Decode(&root); err != nil || root == nil {
		return raw
	}

	normalizeSchemaNode(root)

	out, err := json.Marshal(root)
	if err != nil {
		return raw
	}
	return out
}

func normalizeSchemaNode(m map[string]any) {
	if rawType, ok := m["type"]; ok {
		if norm, keep := normalizeTypeValue(rawType); keep {
			m["type"] = norm
		} else {
			delete(m, "type")
		}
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
			for _, v := range sub {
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
			for _, el := range arr {
				if child, ok := el.(map[string]any); ok {
					normalizeSchemaNode(child)
				}
			}
		}
	}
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
