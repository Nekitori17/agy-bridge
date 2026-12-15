package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"strconv"
	"strings"
	"time"

	"agy-bridge/internal/gemini"
	"agy-bridge/internal/openai"
)

func (s *Server) handleFiles(w http.ResponseWriter, r *http.Request, rest string) {
	if rest == "files:register" {
		if r.Method != http.MethodPost {
			writeError(w, http.StatusMethodNotAllowed, "POST required", "INVALID_ARGUMENT")
			return
		}
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		s.handleFilesRegister(w, r, raw)
		return
	}

	if rest == "files" || rest == "files/" {
		switch r.Method {
		case http.MethodGet:
			s.handleListFiles(w, r)
		case http.MethodPost:
			s.handleFilesUpload(w, r, rest)
		default:
			writeError(w, http.StatusMethodNotAllowed, "GET or POST required", "INVALID_ARGUMENT")
		}
		return
	}

	idPart := strings.TrimPrefix(rest, "files/")
	if strings.HasSuffix(idPart, ":download") {
		s.handleFilesDownload(w, r, rest)
		return
	}
	idPart = strings.TrimSuffix(idPart, "/")
	if idPart == "" {
		s.handleListFiles(w, r)
		return
	}

	switch r.Method {
	case http.MethodGet:
		s.handleGetFile(w, r, idPart)
	case http.MethodDelete:
		s.handleDeleteFile(w, r, idPart)
	default:
		writeError(w, http.StatusMethodNotAllowed, "GET or DELETE required", "INVALID_ARGUMENT")
	}
}

func (s *Server) handleFilesRegister(w http.ResponseWriter, r *http.Request, raw []byte) {
	var body struct {
		URIs []string `json:"uris"`
		URI  string   `json:"uri"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		writeError(w, http.StatusBadRequest, "parse body: "+err.Error(), "INVALID_ARGUMENT")
		return
	}
	if body.URI != "" {
		body.URIs = append(body.URIs, body.URI)
	}
	now := time.Now().UTC().Format(time.RFC3339)
	var out []gemini.File
	for _, u := range body.URIs {
		u = strings.TrimSpace(u)
		if u == "" {
			continue
		}
		id := newID("file_")
		f := gemini.File{
			Name:        "files/" + id,
			DisplayName: u,
			URI:         u,
			CreateTime:  now,
			UpdateTime:  now,
			State:       "ACTIVE",
			Source:      "REGISTERED",
		}
		s.files.put(f, "", nil)
		out = append(out, f)
	}
	if len(out) == 1 && body.URI != "" {
		writeJSON(w, map[string]any{"file": out[0]})
		return
	}
	writeJSON(w, map[string]any{"files": out})
}

func (s *Server) handleFilesUpload(w http.ResponseWriter, r *http.Request, rest string) {
	if r.Method != http.MethodPost && r.Method != http.MethodPut {
		writeError(w, http.StatusMethodNotAllowed, "POST or PUT required", "INVALID_ARGUMENT")
		return
	}

	uploadType := strings.ToLower(strings.TrimSpace(r.URL.Query().Get("uploadType")))
	if uploadType == "resumable" || r.Header.Get("X-Goog-Upload-Command") != "" {
		s.handleResumableFileUpload(w, r)
		return
	}

	raw, ok := s.readBody(w, r)
	if !ok {
		return
	}

	var displayName, mimeType string
	var fileBytes []byte

	ct := r.Header.Get("Content-Type")
	mediaType, params, _ := mime.ParseMediaType(ct)
	if strings.HasPrefix(mediaType, "multipart/") && params["boundary"] != "" {
		mr := multipart.NewReader(bytes.NewReader(raw), params["boundary"])
		for {
			part, err := mr.NextPart()
			if err == io.EOF {
				break
			}
			if err != nil {
				writeError(w, http.StatusBadRequest, "multipart parse: "+err.Error(), "INVALID_ARGUMENT")
				return
			}
			pdata, _ := io.ReadAll(part)
			partCT := part.Header.Get("Content-Type")
			if part.FormName() == "metadata" || (len(fileBytes) == 0 && strings.Contains(strings.ToLower(partCT), "application/json")) {
				var meta struct {
					File struct {
						DisplayName string `json:"displayName"`
						MimeType    string `json:"mimeType"`
					} `json:"file"`
					DisplayName string `json:"displayName"`
					MimeType    string `json:"mimeType"`
				}
				if json.Unmarshal(pdata, &meta) == nil {
					if meta.File.DisplayName != "" {
						displayName = meta.File.DisplayName
					} else if meta.DisplayName != "" {
						displayName = meta.DisplayName
					}
					if meta.File.MimeType != "" {
						mimeType = meta.File.MimeType
					} else if meta.MimeType != "" {
						mimeType = meta.MimeType
					}
				}
				continue
			}
			fileBytes = pdata
			if displayName == "" && part.FileName() != "" {
				displayName = part.FileName()
			}
			if mimeType == "" && partCT != "" {
				mimeType = partCT
			}
		}
	} else {
		// Check if body is JSON metadata-only create call
		trimmed := bytes.TrimSpace(raw)
		if strings.Contains(strings.ToLower(mediaType), "application/json") && len(trimmed) > 0 && trimmed[0] == '{' {
			var meta struct {
				File struct {
					DisplayName string `json:"displayName"`
					MimeType    string `json:"mimeType"`
				} `json:"file"`
			}
			if json.Unmarshal(trimmed, &meta) == nil && (meta.File.DisplayName != "" || meta.File.MimeType != "") {
				displayName = meta.File.DisplayName
				mimeType = meta.File.MimeType
			}
		}
		if displayName == "" && mimeType == "" {
			fileBytes = raw
			mimeType = r.Header.Get("X-Goog-Upload-Header-Content-Type")
			if mimeType == "" {
				mimeType = ct
			}
			displayName = r.Header.Get("X-Goog-Upload-File-Name")
		}
	}

	if mimeType == "" && len(fileBytes) > 0 {
		mimeType = http.DetectContentType(fileBytes)
	}
	if mimeType == "" {
		mimeType = "application/octet-stream"
	}
	if displayName == "" {
		displayName = "upload.bin"
	}

	gf, code, errMsg := s.uploadToOpenAIOrLocal(r.Context(), s.anyUpstreamKey(r), r, displayName, mimeType, "user_data", fileBytes)
	if code != 0 {
		writeError(w, code, errMsg, gemini.HTTPStatusToGoogleStatus(code))
		return
	}
	writeJSON(w, map[string]any{"file": gf})
}

func (s *Server) handleResumableFileUpload(w http.ResponseWriter, r *http.Request) {
	cmd := strings.ToLower(strings.TrimSpace(r.Header.Get("X-Goog-Upload-Command")))
	uploadID := strings.TrimSpace(r.URL.Query().Get("upload_id"))

	if strings.Contains(cmd, "start") || uploadID == "" {
		raw, ok := s.readBody(w, r)
		if !ok {
			return
		}
		var meta struct {
			File struct {
				DisplayName string `json:"displayName"`
				MimeType    string `json:"mimeType"`
			} `json:"file"`
		}
		_ = json.Unmarshal(raw, &meta)
		mimeType := r.Header.Get("X-Goog-Upload-Header-Content-Type")
		if mimeType == "" {
			mimeType = meta.File.MimeType
		}
		displayName := r.Header.Get("X-Goog-Upload-File-Name")
		if displayName == "" {
			displayName = meta.File.DisplayName
		}
		sess := s.files.newSession(displayName, mimeType)

		if !strings.Contains(cmd, "upload") && !strings.Contains(cmd, "finalize") {
			w.Header().Set("X-Goog-Upload-Status", "active")
			w.Header().Set("X-Goog-Upload-URL", requestBaseURL(r)+r.URL.Path+"?upload_id="+sess.id+"&uploadType=resumable")
			w.Header().Set("X-Goog-Upload-Chunk-Granularity", "262144")
			w.WriteHeader(http.StatusOK)
			return
		}
		uploadID = sess.id
		if strings.Contains(cmd, "upload") {
			sess.buf.Write(raw)
		}
	} else {
		sess, ok := s.files.getSession(uploadID)
		if !ok {
			writeError(w, http.StatusNotFound, "unknown upload session", "NOT_FOUND")
			return
		}
		if cmd == "query" {
			w.Header().Set("X-Goog-Upload-Status", "active")
			w.Header().Set("X-Goog-Upload-Size-Received", strconv.Itoa(sess.buf.Len()))
			w.WriteHeader(http.StatusOK)
			return
		}
		if strings.Contains(cmd, "upload") || cmd == "" {
			raw, ok := s.readBody(w, r)
			if !ok {
				return
			}
			sess.buf.Write(raw)
		}
	}

	sess, ok := s.files.getSession(uploadID)
	if !ok {
		writeError(w, http.StatusNotFound, "unknown upload session", "NOT_FOUND")
		return
	}

	if !strings.Contains(cmd, "finalize") && cmd != "" {
		w.Header().Set("X-Goog-Upload-Status", "active")
		w.Header().Set("X-Goog-Upload-Size-Received", strconv.Itoa(sess.buf.Len()))
		w.WriteHeader(http.StatusOK)
		return
	}

	data := sess.buf.Bytes()
	displayName := sess.displayName
	mimeType := sess.mimeType
	s.files.deleteSession(uploadID)

	if mimeType == "" && len(data) > 0 {
		mimeType = http.DetectContentType(data)
	}
	if displayName == "" {
		displayName = "upload.bin"
	}

	gf, code, errMsg := s.uploadToOpenAIOrLocal(r.Context(), s.anyUpstreamKey(r), r, displayName, mimeType, "user_data", data)
	if code != 0 {
		writeError(w, code, errMsg, gemini.HTTPStatusToGoogleStatus(code))
		return
	}
	w.Header().Set("X-Goog-Upload-Status", "final")
	writeJSON(w, map[string]any{"file": gf})
}

func (s *Server) uploadToOpenAIOrLocal(ctx context.Context, key string, r *http.Request, displayName, mimeType, purpose string, data []byte) (gemini.File, int, string) {
	sum := sha256.Sum256(data)
	shaHex := hex.EncodeToString(sum[:])

	var openAIID string
	var gf gemini.File

	if s.Cfg.UpstreamBase != "" && key != "" && len(data) > 0 {
		purposes := []string{purpose, "assistants", "batch"}
		for _, p := range purposes {
			body, ct, err := openai.BuildMultipartFileUpload(displayName, mimeType, p, data)
			if err != nil {
				return gemini.File{}, http.StatusBadRequest, err.Error()
			}
			resp, err := s.doUpstream(ctx, http.MethodPost, key, "/files", ct, body, false)
			if err != nil {
				break
			}
			if resp.StatusCode == http.StatusOK || resp.StatusCode == http.StatusCreated {
				of, derr := openai.DecodeOpenAIFile(resp.Body)
				resp.Body.Close()
				if derr == nil && of.ID != "" {
					openAIID = of.ID
					name := "files/" + of.ID
					uri := requestBaseURL(r) + "/v1beta/" + name
					gf = openai.ToGeminiFile(of, name, displayName, mimeType, shaHex, uri)
					gf.DownloadURI = requestBaseURL(r) + "/download/v1beta/" + name + ":download?alt=media"
					s.files.put(gf, openAIID, data)
					return gf, 0, ""
				}
				break
			}
			errBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			status := resp.StatusCode
			resp.Body.Close()
			if status == http.StatusNotFound || status == http.StatusMethodNotAllowed || status == http.StatusNotImplemented {
				break
			}
			if status == http.StatusBadRequest && strings.Contains(strings.ToLower(string(errBytes)), "purpose") {
				continue
			}
			if status >= 400 {
				return gemini.File{}, status, string(errBytes)
			}
		}
	}

	// Local fallback when upstream does not support /files or metadata-only create.
	id := newID("file_")
	name := "files/" + id
	now := time.Now().UTC().Format(time.RFC3339)
	exp := time.Now().UTC().Add(48 * time.Hour).Format(time.RFC3339)
	gf = gemini.File{
		Name:           name,
		DisplayName:    displayName,
		MimeType:       mimeType,
		SizeBytes:      strconv.Itoa(len(data)),
		CreateTime:     now,
		UpdateTime:     now,
		ExpirationTime: exp,
		Sha256Hash:     shaHex,
		URI:            requestBaseURL(r) + "/v1beta/" + name,
		DownloadURI:    requestBaseURL(r) + "/download/v1beta/" + name + ":download?alt=media",
		State:          "ACTIVE",
		Source:         "UPLOADED",
	}
	s.files.put(gf, openAIID, data)
	return gf, 0, ""
}

func (s *Server) handleListFiles(w http.ResponseWriter, r *http.Request) {
	merged := map[string]gemini.File{}
	for _, f := range s.files.list() {
		merged[f.Name] = f
	}

	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/files", "", nil, false)
		if err == nil {
			if resp.StatusCode == http.StatusOK {
				if list, derr := openai.DecodeOpenAIFileList(resp.Body); derr == nil {
					for _, of := range list {
						name := "files/" + of.ID
						if _, exists := merged[name]; !exists {
							uri := requestBaseURL(r) + "/v1beta/" + name
							merged[name] = openai.ToGeminiFile(of, name, of.Filename, "", "", uri)
						}
					}
				}
			}
			resp.Body.Close()
		}
	}

	all := make([]gemini.File, 0, len(merged))
	for _, f := range merged {
		all = append(all, f)
	}
	q := r.URL.Query()
	page, nextToken := paginateSlice(all, q.Get("pageSize"), q.Get("pageToken"), 50)
	res := map[string]any{"files": page}
	if nextToken != "" {
		res["nextPageToken"] = nextToken
	}
	writeJSON(w, res)
}

func (s *Server) handleGetFile(w http.ResponseWriter, r *http.Request, idPart string) {
	if sf, ok := s.files.get(idPart); ok {
		writeJSON(w, sf.meta)
		return
	}
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/files/"+idPart, "", nil, false)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				if of, derr := openai.DecodeOpenAIFile(resp.Body); derr == nil && of.ID != "" {
					name := "files/" + of.ID
					writeJSON(w, openai.ToGeminiFile(of, name, of.Filename, "", "", requestBaseURL(r)+"/v1beta/"+name))
					return
				}
			}
		}
	}
	writeError(w, http.StatusNotFound, "file not found: "+idPart, "NOT_FOUND")
}

func (s *Server) handleFilesDownload(w http.ResponseWriter, r *http.Request, rest string) {
	if r.Method != http.MethodGet {
		writeError(w, http.StatusMethodNotAllowed, "GET required", "INVALID_ARGUMENT")
		return
	}
	idPart := strings.TrimPrefix(rest, "files/")
	idPart = strings.TrimSuffix(idPart, ":download")
	idPart = strings.TrimSuffix(idPart, "/")

	if sf, ok := s.files.get(idPart); ok {
		if len(sf.data) > 0 {
			if sf.meta.MimeType != "" {
				w.Header().Set("Content-Type", sf.meta.MimeType)
			}
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(sf.data)
			return
		}
		if sf.openAIFileID != "" {
			idPart = sf.openAIFileID
		}
	}

	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodGet, key, "/files/"+idPart+"/content", "", nil, false)
		if err == nil {
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				if ct := resp.Header.Get("Content-Type"); ct != "" {
					w.Header().Set("Content-Type", ct)
				}
				w.WriteHeader(http.StatusOK)
				_, _ = io.Copy(w, resp.Body)
				return
			}
		}
	}
	writeError(w, http.StatusNotFound, "file content not found: "+idPart, "NOT_FOUND")
}

func (s *Server) handleDeleteFile(w http.ResponseWriter, r *http.Request, idPart string) {
	sf, hadLocal := s.files.delete(idPart)
	upstreamID := idPart
	if sf != nil && sf.openAIFileID != "" {
		upstreamID = sf.openAIFileID
	}
	deletedUpstream := false
	key := s.anyUpstreamKey(r)
	if s.Cfg.UpstreamBase != "" && key != "" {
		resp, err := s.doUpstream(r.Context(), http.MethodDelete, key, "/files/"+upstreamID, "", nil, false)
		if err == nil {
			if resp.StatusCode < 400 {
				deletedUpstream = true
			}
			resp.Body.Close()
		}
	}
	if !hadLocal && !deletedUpstream {
		writeError(w, http.StatusNotFound, "file not found: "+idPart, "NOT_FOUND")
		return
	}
	writeJSON(w, map[string]any{})
}

func (s *Server) resolveRequestFiles(ctx context.Context, key string, req *gemini.Request) {
	resolveParts := func(parts []gemini.Part) {
		for i := range parts {
			fd := parts[i].FileData
			if fd == nil || fd.FileURI == "" {
				continue
			}
			sf, ok := s.files.get(fd.FileURI)
			if !ok {
				continue
			}
			if sf.meta.MimeType != "" && fd.MimeType == "" {
				fd.MimeType = sf.meta.MimeType
			}
			if len(sf.data) > 0 && (strings.HasPrefix(strings.ToLower(fd.MimeType), "image/") ||
				strings.HasPrefix(strings.ToLower(fd.MimeType), "text/") ||
				fd.MimeType == "application/json" ||
				fd.MimeType == "application/pdf") {
				parts[i].InlineData = &gemini.Blob{
					MimeType: fd.MimeType,
					Data:     base64.StdEncoding.EncodeToString(sf.data),
				}
				parts[i].FileData = nil
				continue
			}
			if sf.openAIFileID != "" {
				fd.FileURI = "openai-file://" + sf.openAIFileID
			}
		}
	}
	if req.SystemInstruction != nil {
		resolveParts(req.SystemInstruction.Parts)
	}
	for i := range req.Contents {
		resolveParts(req.Contents[i].Parts)
	}
}

func requestBaseURL(r *http.Request) string {
	scheme := "http"
	if r.TLS != nil {
		scheme = "https"
	}
	host := r.Host
	if host == "" {
		host = "127.0.0.1"
	}
	return scheme + "://" + host
}
