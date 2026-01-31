# End-to-end “Scan → Upload → OCR → Solve” Implementation Plan (Spring Boot)

Decision
- UX mode: 2 (prompt user on main page before filling board)
- Persistence scope: B (per-upload-id, multi-upload aware; also track latest)
- Tesseract data: Yes (present under src/main/resources/tessdata or via TESSDATA_PREFIX / -Dtessdata.path)

Goal
- After scanning a QR code from the desktop app, a phone opens an upload page and sends a screenshot.
- Server saves the image, runs Java-based OCR, and stores a 9×9 grid per uploadId.
- On the main solver page (index.html), the user is prompted to “Use last uploaded OCR grid?”; if accepted, the board is auto-filled. User clicks Solve; existing solver API returns solutions.
- Minimize risk to index.html’s established solve UX.

---

## Scope

In scope
- Server-side OCR in Java using Bytedeco OpenCV + Tesseract via `SudokuOcr`.
- Upload flow and OCR result storage keyed by `uploadId`.
- Lightweight integration on `index.html` that only pre-fills board upon explicit user confirmation.
- APIs to fetch OCR grids: by id and latest.
- QR/Meta endpoint to help the phone reach the upload page over LAN.

Out of scope (for this increment)
- Persisting OCR results across restarts (memory-only for now).
- Complex multi-tenant sessions, auth, CSRF hardening for external networks.
- Heavy UI redesigns of the main page or solver workflow.

---

## Architecture Overview

Components
- FileShareController (Spring MVC)
  - POST /fileshare/upload: save file, run OCR, generate uploadId, store `grid` in memory.
  - GET /fileshare/ocr/{id}: returns `{ uploadId, grid }` or `{ error }`.
  - GET /fileshare/ocr/latest: returns most recent OCR if available.
  - GET /fileshare/meta: returns `{ uploadUrl, qrPng }` for QR consumption.
  - GET /fileshare/qr.png: server-side QR generation (ZXing). Contingency: fallback to client-side QR if Maven fetch blocked.
  - Redirects for `upload.html` passing `message` and `uploadId` in query.
- SudokuOcr (Java)
  - `extractGridFromImage(String path) -> int[9][9]` using OpenCV preprocessing + Tesseract single-char reads with filtering.
  - Writes debug artifacts to `ocr-debug-cells/` for diagnostics.
- OCR store (in-memory)
  - `Map<String, int[][]> OCR_STORE`, `latestUploadId` volatile reference.
- Main UI (index.html)
  - On load, fetch `/fileshare/ocr/{uploadId}` if present in query; else `/fileshare/ocr/latest`.
  - Prompt user and pre-fill board on accept. User then clicks Solve (existing flow remains).

Configuration keys
- `server.port`, `server.address` (typ. 8081, 0.0.0.0)
- `fileshare.upload-dir` (default `uploads`)
- `tessdata.path` or `TESSDATA_PREFIX` (optional override; otherwise bundled `src/main/resources/tessdata`)

---

## API Contracts

1) POST /fileshare/upload
- Request: multipart/form-data with part `file` (image/*).
- Behavior:
  - Saves to `${fileshare.upload-dir}/${safeFilename}` (sanitized: `[A-Za-z0-9._-]` only; no leading dots).
  - Runs OCR synchronously; creates `uploadId=UUID()`.
  - On success (regardless of OCR outcome), redirect:
    - `302 Location: /fileshare/upload.html?message=Success!%20File%20transferred.&uploadId=<uuid>`
- Failure:
  - If file missing: `302 Location: /fileshare/upload.html?message=Please%20select%20a%20file.`

2) GET /fileshare/ocr/{id}
- Response 200 JSON:
  - Success: `{ "uploadId": "<uuid>", "grid": [[...9], ... 9] }`
  - Not found: `{ "error": "not-found" }`

3) GET /fileshare/ocr/latest
- Response 200 JSON:
  - Success (if exists): `{ "uploadId": "<uuid>", "grid": [...] }`
  - Empty: `{ "error": "empty" }`

4) GET /fileshare/meta
- Response 200 JSON:
  - `{ "uploadUrl": "http://<host>:<port>/fileshare/upload-page", "qrPng": "/fileshare/qr.png?text=http%3A%2F%2F<host>%3A<port>%2Ffileshare%2Fupload-page" }`

5) GET /fileshare/qr.png?text=<url-encoded>
- Response 200: image/png

---

## User Flows

1) Scan QR → Upload
- Desktop shows QR pointing to `/fileshare/upload-page`.
- Phone scans and opens `/fileshare/upload.html`.
- User selects screenshot and uploads.
- Server saves file → runs OCR → assigns uploadId → redirects back to `/fileshare/upload.html?message=Success!&uploadId=<uuid>`.

2) Transfer to Solver page
- On `upload.html`, show a CTA “Open Sudoku” linking to `/index.html?uploadId=<uuid>` (optional but recommended).
- Alternatively, user manually opens the main page.

3) Prompt on main page
- `index.html` fetches `/fileshare/ocr/<uploadId>` from the URL or falls back to `/fileshare/ocr/latest`.
- If grid found, prompt: “Use last uploaded OCR grid?”.
- On accept, inputs are filled; board remains editable.

4) Solve
- User clicks Solve; existing API is called; solutions are displayed (unchanged).

---

## Acknowledgement Behavior (Mobile)

- After upload:
  - Redirect includes `message=Success! File transferred.` and `uploadId=<uuid>`.
  - `upload.html` should display the message and (optional) an “Open Sudoku” button linking to `/index.html?uploadId=<uuid>`.
- Rationale: ensures clear acknowledgement on phone and one-tap transition to main page.

---

## Non-functional Requirements

Performance targets
- Typical screenshot: OCR end-to-end within ~1–2s on Apple Silicon (single request).
- Large photos or noisy images: up to ~5s acceptable.
- Keep synchronous for now; revisit async if concurrent load grows.

Resource and concurrency
- OCR is CPU-bound; synchronous execution serializes per-request processing.
- If concurrency increases:
  - Move OCR to a bounded executor or queue.
  - Expose `/fileshare/ocr/status/{id}` and process async; `upload.html` can poll or link to main page with id.

Logging/Observability
- Log uploadId, client IP, original filename, saved path, OCR duration (ms), filled-cell count, and summary stats (min/avg confidence if available).
- Write grid overlay and per-cell artifacts to `ocr-debug-cells/` for triage.

Security
- Filename sanitization (done).
- Optional content-type and extension checks (allow image/* only).
- Upload size limits via Spring config (e.g., `spring.servlet.multipart.max-file-size`).
- LAN-only exposure recommended; do not internet-expose without auth/CSRF/captcha.

Privacy/Retention
- In-memory OCR store is volatile. Clarify retention policy for files in `uploads/`:
  - Option: periodic cleanup (e.g., delete files and OCR entries older than N hours).
  - Option: expose admin endpoint to purge old entries.

---

## Failure Modes and UX

- OCR failure or low confidence:
  - `/fileshare/upload` still returns success (file saved).
  - `/fileshare/ocr/{id}` may not exist (if OCR exception): index prompt will not appear; user can still manually type or paste.
- Network isolation:
  - If corporate Wi-Fi blocks peer access, hotspot or home Wi-Fi allows it. Not an app defect.
- ZXing dependency fetch failures (build/IDE warnings):
  - Production server can run fine with cached dependencies.
  - If build cannot fetch ZXing, fallback to client-side QR rendering on `fileshare/index.html` with a small JS lib (qrious) or show plain upload URL text.

---

## Testing Plan

Unit
- FileShareController: sanitize filename, upload flow, redirects parameterization.
- OCR API responses: `ocr/{id}`, `ocr/latest` with present/absent conditions.

Integration
- End-to-end upload of known sample: verify grid values approximate expected digits (at least filled count reasonable for screenshot quality).
- Verify redirect contains `uploadId`; manual navigation to `/index.html?uploadId=<uuid>` triggers prompt and fills board upon acceptance.

Manual scenarios
- Hotspot vs corporate SSID (client isolation).
- Large images, rotated images (should still detect corners or fail gracefully).
- Empty/blank grids: board remains unchanged; user manually enters digits.

---

## Build and Dependency Notes

- If Maven Central fetches time out (common on corporate networks):
  - `mvn -U -DskipTests package` (force updates)
  - Or purge cached failed descriptors and rebuild:
    - `mvn dependency:purge-local-repository -DmanualInclude=com.google.zxing:core,com.google.zxing:javase -DreResolve=false`
    - Then: `mvn -U -DskipTests package`
  - Ensure proxy/TLS to repo.maven.apache.org is allowed.
- Contingency: move QR to client-side to remove ZXing from the server dependency path.

---

## Implementation Checklist

Server (done unless noted)
- [x] Save uploads to `${fileshare.upload-dir}` (default `uploads/`).
- [x] Generate `uploadId` and store OCR result in `OCR_STORE` by id; track `latestUploadId`.
- [x] Run `SudokuOcr.extractGridFromImage(path)` synchronously; do not block upload success on OCR failure.
- [x] Redirect to `/fileshare/upload.html?message=Success!&uploadId=<uuid>`.
- [x] Provide JSON endpoints: `/fileshare/ocr/{id}`, `/fileshare/ocr/latest`.
- [x] `/fileshare/meta` and `/fileshare/qr.png`.
- [ ] Optional: periodic cleanup of old files/OCR entries (TTL).

Front-end (minimal, safe)
- [x] `index.html`: on load, fetch `/fileshare/ocr/<uploadId>` (from query) or `/fileshare/ocr/latest`. Prompt user to apply; pre-fill board if accepted. Preserve existing Solve flow.
- [ ] `upload.html`: display `message` and show “Open Sudoku” button deep-linking to `/index.html?uploadId=<uuid>` (recommended for smoother UX).

Config/ops
- [x] Provide tessdata at `src/main/resources/tessdata` (eng.traineddata). Alternatively, set `TESSDATA_PREFIX` or `-Dtessdata.path`.
- [ ] Enforce upload size and MIME type limits (optional hardening).
- [ ] Add logging of OCR duration and filled count.

---

## Risks and Mitigations

- Risk: Screenshot digits too thin/pale → OCR zeros.
  - Mitigation: current Java pipeline shrinks ROI, thresholds with color gating and morphology; template fallback is used in `extractGridAndConfFromImage`. If accuracy is insufficient, swap to that variant or tune thresholds.
- Risk: Build fails to resolve ZXing under corporate proxy.
  - Mitigation: Client-side QR generation or display raw URL.
- Risk: Multiple users overwrite `latest` unexpectedly.
  - Mitigation: Use explicit `uploadId` on index URL; prompt text can include the id for clarity.
- Risk: Memory growth from unlimited uploads.
  - Mitigation: TTL cleanup of `OCR_STORE` and filesystem.

---

## Open Questions

1) How long should OCR results and uploaded files be retained? (TTL)
2) Should we disable OCR for images above a size threshold or downscale first?
3) Do we need to expose a small “review grid” page for manual edits before sending to main page? (Out of scope now)
4) Should we include confidence overlay on the main page (e.g., low-confidence cells highlighted) when filling from OCR?

---

## Acceptance Criteria

- Uploading a screenshot via `/fileshare/upload.html` stores the image and returns to the page with a success message and `uploadId` in the URL.
- Hitting `/index.html?uploadId=<uuid>` prompts to use the OCR grid; accepting fills the 9×9 inputs.
- Clicking Solve produces solutions via the existing API with no regressions to the established UX.
- `/fileshare/ocr/{id}` and `/fileshare/ocr/latest` return correct JSON.
- If OCR fails, the upload still succeeds and the main page remains unchanged unless valid OCR is present.

---

## Notes Specific to This Repo

- File storage directory: `uploads/` (confirmed; e.g., `uploads/1000730064.jpg`).
- Debug artifacts: `ocr-debug-cells/` created per OCR run with overlays and per-cell images.
- Current Maven warnings observed are due to dependency fetch issues; the running app works. For clean builds on restricted networks, use the commands above or migrate QR rendering client-side to remove the server ZXing dependency.

---

## Next Steps (Small Enhancements)

- Add a CTA on `upload.html`:
  - “Open Sudoku” → `/index.html?uploadId=<uuid>`
- Add simple TTL cleanup (e.g., delete files/OCR entries older than 24h on a fixed-rate scheduler).
- Log timing metrics: upload save time, OCR time, filled cell count; include uploadId to correlate.
