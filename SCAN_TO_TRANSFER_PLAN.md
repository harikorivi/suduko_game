# Scan-to-Transfer (QR-based LAN Upload) — Implementation Plan for Existing Spring Boot Project

This document outlines a concrete plan to implement a "Scan-to-Transfer" utility in the current Spring Boot project. The feature enables quick file transfer from a phone to the PC by scanning a QR code that encodes a LAN URL for a simple upload page.

The implementation is designed to:
- Keep all existing Sudoku APIs and UI untouched.
- Add the feature under its own namespace: `/fileshare`.
- Use static pages (no Thymeleaf), with a tiny controller to generate QR and handle uploads.

---

## Objectives

- Show a PC page with a QR code containing an upload URL accessible on the same LAN.
- When scanned on a mobile phone, open a simple upload page to send a file to the PC.
- Save the uploaded file to a configurable folder with safe filenames.
- Avoid introducing a templating engine and avoid interfering with existing endpoints or static content.

---

## High-level Architecture

- Server (Spring Boot):
  - Endpoints under `/fileshare`:
    - `/fileshare/meta` — JSON with upload URL and QR PNG path.
    - `/fileshare/qr.png` — Generates QR PNG for a given text.
    - `/fileshare/upload` — Receives file posts.
  - Static pages in `src/main/resources/static/fileshare/`:
    - `index.html` — PC QR view (fetches meta and shows QR).
    - `upload.html` — Mobile upload form.
- Connectivity: phone and PC must be on the same Wi‑Fi network.
- Discovery: the server detects its own LAN IPv4 and encodes the upload page URL in a QR code.

---

## Changes Summary (What will be added)

- pom.xml: add ZXing dependencies.
- application.properties: set server binding to LAN, multipart limits, and upload directory.
- New controller: `com.example.fileshare.FileShareController` with endpoints for meta, QR generation, and upload handling.
- New static pages:
  - `src/main/resources/static/fileshare/index.html`
  - `src/main/resources/static/fileshare/upload.html`
- Filename sanitizer utility logic within the controller.
- No changes to existing Sudoku endpoints or static pages.

---

## Dependencies (pom.xml)

Add ZXing to generate QR codes.

```xml
<!-- ZXing for QR code generation -->
<dependency>
    <groupId>com.google.zxing</groupId>
    <artifactId>core</artifactId>
    <version>3.5.3</version>
</dependency>
<dependency>
    <groupId>com.google.zxing</groupId>
    <artifactId>javase</artifactId>
    <version>3.5.3</version>
</dependency>
```

Notes:
- Project uses Spring Boot 2.7.18 and Java 17; ZXing 3.5.x is compatible.
- No Thymeleaf will be introduced; static pages will be sufficient.

---

## Configuration (src/main/resources/application.properties)

Add or verify the following:

```
# Bind to all interfaces so phones on LAN can reach it
server.address=0.0.0.0

# Upload directory (relative to project root unless absolute path given)
fileshare.upload-dir=uploads

# Multipart size limits (adjust as necessary)
spring.servlet.multipart.max-file-size=50MB
spring.servlet.multipart.max-request-size=50MB

# Optional: restrict content types (comma-separated)
# fileshare.allowed-content-types=image/png,image/jpeg,image/webp,application/pdf
```

---

## Controller Design

Create a new controller class at `src/main/java/com/example/fileshare/FileShareController.java`.

Endpoints:
- `GET /fileshare/meta`:
  - Returns JSON with:
    - `uploadUrl`: e.g., `http://192.168.1.5:8080/fileshare/upload-page`
    - `qrPng`: e.g., `/fileshare/qr.png?text=http%3A%2F%2F192.168.1.5%3A8080%2Ffileshare%2Fupload-page`
  - Detects LAN IPv4 using `NetworkInterface` enumeration. Fallbacks described below.
- `GET /fileshare/qr.png?text=...`:
  - Generates a 300–350 px PNG QR using ZXing.
- `GET /fileshare/upload-page`:
  - Served by Spring static resource handling: `/static/fileshare/upload.html`.
- `POST /fileshare/upload`:
  - Accepts `MultipartFile` named `file`.
  - Sanitizes filename and saves to `fileshare.upload-dir`.
  - Redirects to `/fileshare/upload-page?message=Success` on success.

### Sample Controller Skeleton

```java
package com.example.fileshare;

import com.google.zxing.BarcodeFormat;
import com.google.zxing.client.j2se.MatrixToImageWriter;
import com.google.zxing.common.BitMatrix;
import com.google.zxing.qrcode.QRCodeWriter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.env.Environment;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Controller;
import org.springframework.util.StringUtils;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import javax.servlet.http.HttpServletRequest;
import java.io.ByteArrayOutputStream;
import java.net.*;
import java.nio.file.*;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;

@Controller
@RequestMapping("/fileshare")
public class FileShareController {

    @Value("${fileshare.upload-dir:uploads}")
    private String uploadDir;

    private final Environment env;

    public FileShareController(Environment env) {
        this.env = env;
    }

    @GetMapping("/meta")
    @ResponseBody
    public Map<String, String> meta(HttpServletRequest request) {
        String ip = resolveLanIp().orElseGet(() -> fallbackIp(request));
        int port = resolvePort();
        String uploadUrl = "http://" + ip + ":" + port + "/fileshare/upload-page";
        String qrEndpoint = "/fileshare/qr.png?text=" + URLEncoder.encode(uploadUrl, java.nio.charset.StandardCharsets.UTF_8);

        Map<String, String> map = new HashMap<>();
        map.put("uploadUrl", uploadUrl);
        map.put("qrPng", qrEndpoint);
        return map;
    }

    @GetMapping(value = "/qr.png", produces = MediaType.IMAGE_PNG_VALUE)
    @ResponseBody
    public byte[] qr(@RequestParam("text") String text) throws Exception {
        QRCodeWriter writer = new QRCodeWriter();
        BitMatrix matrix = writer.encode(text, BarcodeFormat.QR_CODE, 350, 350);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        MatrixToImageWriter.writeToStream(matrix, "PNG", bos);
        return bos.toByteArray();
    }

    // Static /fileshare/upload-page is served from resources/static/fileshare/upload.html

    @PostMapping("/upload")
    public String upload(@RequestParam("file") MultipartFile file) throws Exception {
        if (file.isEmpty()) {
            return "redirect:/fileshare/upload-page?message=" + URLEncoder.encode("Please select a file.", "UTF-8");
        }
        Files.createDirectories(Paths.get(uploadDir));
        String safeName = sanitizeFilename(Objects.requireNonNull(file.getOriginalFilename()));
        if (safeName.isEmpty()) {
            safeName = "upload_" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        }
        Path dest = Paths.get(uploadDir).resolve(safeName);
        Files.copy(file.getInputStream(), dest, StandardCopyOption.REPLACE_EXISTING);
        return "redirect:/fileshare/upload-page?message=" + URLEncoder.encode("Success! File transferred.", "UTF-8");
    }

    private Optional<String> resolveLanIp() {
        try {
            Enumeration<NetworkInterface> ifaces = NetworkInterface.getNetworkInterfaces();
            while (ifaces.hasMoreElements()) {
                NetworkInterface iface = ifaces.nextElement();
                if (!iface.isUp() || iface.isLoopback() || iface.isVirtual()) continue;
                Enumeration<InetAddress> addrs = iface.getInetAddresses();
                while (addrs.hasMoreElements()) {
                    InetAddress addr = addrs.nextElement();
                    if (addr instanceof Inet4Address && addr.isSiteLocalAddress()) {
                        return Optional.of(addr.getHostAddress());
                    }
                }
            }
        } catch (Exception ignored) {}
        try {
            return Optional.ofNullable(InetAddress.getLocalHost().getHostAddress());
        } catch (Exception ignored) {}
        return Optional.empty();
    }

    private String fallbackIp(HttpServletRequest request) {
        String ip = request.getLocalAddr();
        if (ip == null || ip.equals("0.0.0.0")) return "127.0.0.1";
        return ip;
    }

    private int resolvePort() {
        String p = env.getProperty("local.server.port");
        if (p == null) p = env.getProperty("server.port");
        try { return Integer.parseInt(p); } catch (Exception ignored) {}
        return 8080;
    }

    private String sanitizeFilename(String name) {
        String base = StringUtils.getFilename(name);
        if (base == null) return "";
        // Allow alphanum, dash, underscore, dot; replace others with '_'
        String cleaned = base.replaceAll("[^A-Za-z0-9._-]", "_");
        // Avoid leading dots (hidden files)
        while (cleaned.startsWith(".")) cleaned = cleaned.substring(1);
        return cleaned;
    }
}
```

---

## Static Pages

Create two static HTML files under `src/main/resources/static/fileshare/`.

### 1) PC View: `index.html` (QR display)

Path: `src/main/resources/static/fileshare/index.html`

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PC File Receiver</title>
  <style>
    body { font-family: sans-serif; text-align: center; padding: 40px; }
    img { border: 10px solid #f0f0f0; border-radius: 10px; margin-top: 20px; }
    .url-box { margin-top: 20px; background: #eee; padding: 10px; display: inline-block; }
    .container { max-width: 640px; margin: 0 auto; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Scan to Upload Screenshot</h1>
    <p>Scan this QR code with your mobile to transfer files.</p>
    <img id="qr" alt="QR Code" width="350" height="350" />
    <div class="url-box">Or visit manually: <b id="url"></b></div>
    <p style="margin-top:30px;color:#666">Ensure your phone and PC are on the same Wi‑Fi.</p>
  </div>

  <script>
    fetch('/fileshare/meta').then(r => r.json()).then(d => {
      document.getElementById('qr').src = d.qrPng;
      document.getElementById('url').textContent = d.uploadUrl;
    }).catch(() => {
      document.getElementById('url').textContent = 'Error resolving upload URL';
    });
  </script>
</body>
</html>
```

Access from PC: `http://localhost:8080/fileshare/` (Spring serves it as a static resource).

### 2) Mobile View: `upload.html` (Upload form)

Path: `src/main/resources/static/fileshare/upload.html`

```html
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Upload Screenshot</title>
  <style>
    body { font-family: sans-serif; padding: 20px; text-align: center; }
    input[type="file"] { margin: 20px 0; padding: 20px; border: 2px dashed #ccc; width: 100%; box-sizing: border-box;}
    button { background-color: #007bff; color: white; padding: 15px 30px; border: none; font-size: 16px; border-radius: 5px; width: 100%; }
    .alert { color: green; font-weight: bold; margin-bottom: 20px; }
  </style>
</head>
<body>
  <h2>Send Screenshot to PC</h2>

  <div id="msg" class="alert" style="display:none"></div>

  <form method="POST" action="/fileshare/upload" enctype="multipart/form-data">
    <input type="file" name="file" accept="image/*" required>
    <br>
    <button type="submit">Transfer File</button>
  </form>

  <script>
    const p = new URLSearchParams(location.search);
    const m = p.get('message');
    if (m) {
      const el = document.getElementById('msg');
      el.textContent = m;
      el.style.display = 'block';
    }
  </script>
</body>
</html>
```

Access from phone after scanning QR: `/fileshare/upload-page`.

---

## IP Detection Strategy

- Prefer the first site-local IPv4 from active, non-loopback, non-virtual interfaces using `NetworkInterface.getNetworkInterfaces()`.
- Fallback to `InetAddress.getLocalHost().getHostAddress()`.
- Final fallback: `request.getLocalAddr()`; if this is `0.0.0.0`, use `127.0.0.1`.

This ensures a stable URL for QR under most LAN environments (macOS included). Note that some corporate or guest Wi‑Fi networks use client isolation, blocking device-to-device traffic.

---

## Security and Robustness

- Filename sanitization:
  - Strip path components.
  - Allow only `[A-Za-z0-9._-]`; replace others with `_`.
  - Remove leading dots.
  - If empty, fallback to timestamp-based name.
- Enforce multipart limits via Spring properties.
- Optional content type whitelist via `fileshare.allowed-content-types`.
- Consider adding a simple PIN requirement in a future iteration to mitigate drive-by uploads on shared LANs.

---

## Testing Plan

- Unit Tests:
  - Filename sanitizer for path traversal, Unicode, empty names, leading dots.
- Integration Tests:
  - `GET /fileshare/meta` returns 200 and has valid `uploadUrl` and `qrPng`.
  - `GET /fileshare/qr.png?text=...` returns PNG (`image/png`) decodable by a QR library.
  - `POST /fileshare/upload` with a small file:
    - Returns redirect to `/fileshare/upload-page?message=...`
    - File exists under `fileshare.upload-dir`.
  - Over-limit file returns 4xx with a clear message or redirect with error.
- Manual LAN Tests:
  - Start app and open `http://localhost:8080/fileshare` on PC.
  - Scan QR on phone (same Wi‑Fi), verify mobile page loads.
  - Upload an image; verify file appears in `uploads/` and success message is shown.

---

## Run Instructions

1. Ensure dependencies and properties are added (see above sections).
2. Build and run:
   - `mvn spring-boot:run`
3. PC:
   - Open `http://localhost:8080/fileshare` to display the QR code.
4. Phone (same Wi‑Fi):
   - Scan QR and upload a file.

---

## Troubleshooting (Network)

- Firewall:
  - macOS firewall may block inbound connections on 8080. Allow Java/OpenJDK or temporarily disable for testing.
- Same Wi‑Fi:
  - Phone must be on the same LAN (not on cellular data).
- Client Isolation:
  - Some guest networks block intra-LAN device communication. Use a standard home network.

---

## Acceptance Criteria

- Navigating to `/fileshare` on the PC displays a QR code and a manual upload URL based on the LAN IP.
- Scanning the QR on a phone (same Wi‑Fi) opens `/fileshare/upload-page`.
- Uploading a file succeeds, saving to the configured directory with a sanitized filename.
- Existing Sudoku endpoints and UIs function unchanged.

---

## Future Enhancements (Optional)

- PIN-based authorization:
  - Show a PIN on the PC QR page and require it on upload to reduce unauthorized uploads on LAN.
- Multiple file uploads and progress indication.
- Uploaded files listing at `/fileshare/uploads` (read-only), with safe encoding and no directory traversal.
- Auto-clean old uploaded files via a scheduled job (e.g., delete after 24 hours).
- Add a strong Content Security Policy for the static pages.
- Button to copy the upload URL and a “Refresh QR” control.

---

## File and Endpoint Map

- Files to add:
  - `src/main/java/com/example/fileshare/FileShareController.java`
  - `src/main/resources/static/fileshare/index.html`
  - `src/main/resources/static/fileshare/upload.html`
- Endpoints:
  - `GET /fileshare/meta`
  - `GET /fileshare/qr.png?text=...`
  - `GET /fileshare/upload-page` (served as static)
  - `POST /fileshare/upload`

---

## Notes on Project Compatibility

- Spring Boot: 2.7.18
- Java: 17
- ZXing 3.5.x is compatible with these versions.
- The feature is fully namespaced under `/fileshare` to avoid collisions with existing Sudoku APIs under `/api/v1/sudoku` and static assets under `/`.
