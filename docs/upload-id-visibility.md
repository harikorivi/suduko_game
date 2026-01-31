# Upload ID and Image Details Not Showing After Mobile Upload — Investigation & Fix (Concise)

Purpose: Small, token‑light briefing for future reference.

## TL;DR
- Symptom: Sudoku page did not show uploaded ID or image details after mobile upload; message said OCR couldn’t run.
- Root causes:
  1) Frontend (index.html) returned early when `data.grid` was missing → never showed ID or tried client OCR.
  2) Backend `/fileshare/ocr/{id}` returned `{error:"not-found"}` when grid was absent, even if the image existed → client had no `imageUrl` fallback.
- Fixes:
  - Backend now returns `imageUrl` for image‑only cases.
  - Frontend now shows `uploadId`, runs client‑side OCR from `imageUrl`, and previews the extracted grid.

## Files touched
- src/main/java/com/example/fileshare/FileShareController.java
- src/main/resources/static/index.html

## API shapes

1) When OCR succeeded (unchanged):
```
GET /fileshare/ocr/{id}
{
  "uploadId": "...",
  "grid": [[... 9x9 ...]],
  "filled": 37,
  "imageUrl": "/fileshare/image/{id}"
}
```

2) Image‑only (new behavior):
```
GET /fileshare/ocr/{id}
{
  "uploadId": "...",
  "grid": null,
  "filled": 0,
  "status": "image-only",
  "imageUrl": "/fileshare/image/{id}"
}
```

3) Latest (unchanged):
```
GET /fileshare/ocr/latest
{
  "uploadId": "...",
  "grid": [[...]] | null,
  "filled": 0..81,
  "imageUrl": "/fileshare/image/{id}"
}
```

## What changed (short)
- Backend: In `getOcrById`, if grid is missing but file exists, return `uploadId`, `grid:null`, `filled:0`, `status:"image-only"`, and `imageUrl`.
- Frontend: In `tryLoadOcrGrid()`:
  - If `data.grid` missing but `imageUrl`/`uploadId` present:
    - Show “Received upload (ID); running client OCR locally…”
    - Run client OpenCV segmentation + OCR from `imageUrl`.
  - If server grid exists but `filled < 10`, fallback to same client OCR.
  - Show warped grid preview and per‑cell debug thumbnails.

## How to test (quick)
- Open /fileshare/index.html on desktop.
- Upload a Sudoku image from the phone.
- Observe redirect to /index.html?uploadId=... (or open it manually).
- On Sudoku page:
  - Network shows `GET /fileshare/ocr/{id}` with `imageUrl` even if `grid` is null.
  - UI shows ID and runs local OCR; preview appears; cells fill if recognized.

Tip: To force redirect on next upload, clear localStorage key:
`fileshare.lastSeenUploadId`.

## Logs to check
- target/app.log contains lines like:
  - `OCR uploadId=<id> file=<name> durationMs=<n> filledCells=<n>`

## Notes (non‑blocking)
- IDE Maven errors about missing artifacts are unrelated to runtime; the server is running already. To refresh dependencies later:
  - `mvn -U dependency:purge-local-repository`
  - `mvn -U clean package`

## Rollback (if ever needed)
- Revert:
  - The `image-only` branch in `FileShareController#getOcrById`.
  - The early‑return handling and client‑OCR fallback in `index.html::tryLoadOcrGrid()`.

## User messaging now
- Good server OCR → “Loaded OCR grid (ID). Review and press Solve.”
- Weak/missing server OCR → “Received upload (ID); running client OCR locally…” → “Image OCR complete (ID). Review and press Solve.” (or clear failure message).
