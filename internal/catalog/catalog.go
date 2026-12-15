// Package catalog rewrites Antigravity IDE's Cloud Code model catalog.
package catalog

import (
	"encoding/json"
	"log"
	"sort"
	"strings"

	"agy-bridge/internal/gemini"
)

// ExtraModel is an entry injected into the IDE model picker.
type ExtraModel struct {
	ID              string
	DisplayName     string
	ContextLength   int
	MaxOutputTokens int
}

type effortVariant struct {
	suffix      string
	label       string
	displayName string
	level       int
}

var effortVariants = []effortVariant{
	{suffix: "xhigh", label: "XHigh", displayName: "Extra High", level: 100},
	{suffix: "high", label: "High", displayName: "High", level: 3},
	{suffix: "medium", label: "Medium", displayName: "Medium", level: 2},
	{suffix: "low", label: "Low", displayName: "Low", level: 1},
}

// ParseExtras reads "id|Display Name,id2|Other Name" into entries.
func ParseExtras(s string) []ExtraModel {
	var out []ExtraModel
	for _, part := range strings.Split(s, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		id, name, ok := strings.Cut(part, "|")
		id = strings.TrimSpace(id)
		if id == "" {
			continue
		}
		if !ok || strings.TrimSpace(name) == "" {
			name = id
		}
		out = append(out, ExtraModel{ID: id, DisplayName: strings.TrimSpace(name)})
	}
	return out
}

// Rewrite optionally relabels existing models and adds extra entries.
func Rewrite(body []byte, resolve func(string) string, template string, extras []ExtraModel) []byte {
	var doc map[string]json.RawMessage
	if err := json.Unmarshal(body, &doc); err != nil {
		return body
	}
	rawModels, ok := doc["models"]
	if !ok {
		return body
	}
	var models map[string]map[string]any
	if err := json.Unmarshal(rawModels, &models); err != nil || len(models) == 0 {
		return body
	}

	relabelled := 0
	if template != "" {
		for id, m := range models {
			upstream := resolve(id)
			if upstream == "" || upstream == id {
				continue
			}
			name, _ := m["displayName"].(string)
			if name == "" {
				name = id
			}
			next := strings.TrimSpace(strings.NewReplacer("{name}", name, "{model}", upstream).Replace(template))
			if next == "" || next == name || len(next) > 160 {
				continue
			}
			m["displayName"] = next
			relabelled++
		}
	}

	var grouped map[string]any
	hasGrouped := false
	if rawGrouped, ok := doc["groupedModels"]; ok && len(rawGrouped) > 0 {
		if err := json.Unmarshal(rawGrouped, &grouped); err == nil && grouped != nil {
			hasGrouped = true
		}
	}

	added := appendExtras(models, extras, grouped, hasGrouped)
	if relabelled == 0 && len(added) == 0 {
		return body
	}

	encodedModels, err := json.Marshal(models)
	if err != nil {
		return body
	}
	doc["models"] = encodedModels

	if hasGrouped {
		if encodedGrouped, err := json.Marshal(grouped); err == nil {
			doc["groupedModels"] = encodedGrouped
		}
	}
	if len(added) > 0 {
		doc["agentModelSorts"] = addToPickerGroups(doc["agentModelSorts"], added)
	}

	out, err := json.Marshal(doc)
	if err != nil {
		return body
	}
	log.Printf("[catalog] relabelled %d, added %d", relabelled, len(added))
	return out
}

func selectTemplate(models map[string]map[string]any) map[string]any {
	keys := make([]string, 0, len(models))
	for k := range models {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	score := func(m map[string]any) int {
		s := 0
		if m["disabled"] != true {
			s += 100
		}
		if m["quotaInfo"] != nil {
			s += 50
		}
		if dn, _ := m["displayName"].(string); dn != "" {
			s += 20
		}
		if m["supportsThinking"] == true {
			s += 10
		}
		if m["recommended"] == true {
			s += 5
		}
		if p, _ := m["modelProvider"].(string); p == "MODEL_PROVIDER_GOOGLE" {
			s += 2
		}
		return s
	}

	var best map[string]any
	bestScore := -1
	for _, k := range keys {
		m := models[k]
		if sc := score(m); sc > bestScore {
			bestScore = sc
			best = m
		}
	}
	return best
}

func hasEffortSuffix(id string) bool {
	for _, v := range effortVariants {
		if strings.HasSuffix(id, "-"+v.suffix) {
			return true
		}
	}
	return strings.HasSuffix(id, "-max")
}

func appendExtras(models map[string]map[string]any, extras []ExtraModel, grouped map[string]any, hasGrouped bool) []string {
	template := selectTemplate(models)
	if template == nil {
		return nil
	}

	nextEnum := 100001
	for _, m := range models {
		switch v := m["model"].(type) {
		case float64:
			if int(v) >= nextEnum {
				nextEnum = int(v) + 1
			}
		case int:
			if v >= nextEnum {
				nextEnum = v + 1
			}
		}
	}
	allocEnum := func() int {
		id := nextEnum
		nextEnum++
		return id
	}

	addEntry := func(id, displayName string, thinkingLevel int, e ExtraModel) bool {
		if _, exists := models[id]; exists {
			return false
		}
		clone := deepCloneMap(template)
		clone["displayName"] = displayName
		clone["model"] = allocEnum()
		clone["quotaInfo"] = map[string]any{"remainingFraction": 1.0}
		clone["supportsImages"] = true
		clone["supportsThinking"] = true
		clone["recommended"] = true
		if thinkingLevel > 0 {
			clone["thinkingLevel"] = thinkingLevel
		}
		for _, k := range []string{"disabled", "tagTitle", "tagDescription", "vertexModelId", "supportsAdaptiveThinking"} {
			delete(clone, k)
		}
		if e.ContextLength > 0 {
			clone["maxTokens"] = e.ContextLength
		}
		if e.MaxOutputTokens > 0 {
			clone["maxOutputTokens"] = e.MaxOutputTokens
		}
		models[id] = clone
		return true
	}

	var added []string
	for _, e := range extras {
		displayName := gemini.FormatDisplayName(e.DisplayName)
		if displayName == "" {
			displayName = gemini.FormatDisplayName(e.ID)
		}
		if !hasGrouped || hasEffortSuffix(e.ID) {
			if addEntry(e.ID, displayName, 0, e) {
				added = append(added, e.ID)
			}
			continue
		}

		anyAdded := false
		for _, v := range effortVariants {
			vid := e.ID + "-" + v.suffix
			vname := displayName + " (" + v.label + ")"
			if addEntry(vid, vname, v.level, e) {
				added = append(added, vid)
				anyAdded = true
			}
		}
		if anyAdded {
			if _, exists := grouped[e.ID]; !exists {
				levels := make([]map[string]string, 0, len(effortVariants))
				// Display order in the effort dropdown: Low, Medium, High, Extra High.
				for i := len(effortVariants) - 1; i >= 0; i-- {
					v := effortVariants[i]
					levels = append(levels, map[string]string{
						"thinkingSuffix":      v.suffix,
						"thinkingDisplayName": v.displayName,
					})
				}
				grouped[e.ID] = map[string]any{
					"displayName":             displayName,
					"supportedThinkingLevels": levels,
				}
			}
		}
	}
	return added
}

func deepCloneMap(src map[string]any) map[string]any {
	raw, err := json.Marshal(src)
	if err != nil {
		dst := make(map[string]any, len(src))
		for k, v := range src {
			dst[k] = v
		}
		return dst
	}
	var dst map[string]any
	if err := json.Unmarshal(raw, &dst); err != nil {
		return map[string]any{}
	}
	return dst
}

func addToPickerGroups(raw json.RawMessage, ids []string) json.RawMessage {
	if len(raw) == 0 {
		return raw
	}
	var sorts []map[string]json.RawMessage
	if err := json.Unmarshal(raw, &sorts); err != nil || len(sorts) == 0 {
		return raw
	}
	var groups []json.RawMessage
	if err := json.Unmarshal(sorts[0]["groups"], &groups); err != nil || len(groups) == 0 {
		return raw
	}
	var group map[string]json.RawMessage
	if err := json.Unmarshal(groups[0], &group); err != nil {
		return raw
	}
	var modelIDs []string
	if existing, ok := group["modelIds"]; ok {
		_ = json.Unmarshal(existing, &modelIDs)
	}
	seen := make(map[string]bool, len(modelIDs))
	for _, id := range modelIDs {
		seen[id] = true
	}
	for _, id := range ids {
		if !seen[id] {
			seen[id] = true
			modelIDs = append(modelIDs, id)
		}
	}
	encoded, err := json.Marshal(modelIDs)
	if err != nil {
		return raw
	}
	group["modelIds"] = encoded
	encodedGroup, err := json.Marshal(group)
	if err != nil {
		return raw
	}
	groups[0] = encodedGroup
	encodedGroups, err := json.Marshal(groups)
	if err != nil {
		return raw
	}
	sorts[0]["groups"] = encodedGroups
	out, err := json.Marshal(sorts)
	if err != nil {
		return raw
	}
	return out
}
