package com.example.fileshare;

import com.google.zxing.BarcodeFormat;
import com.google.zxing.client.j2se.MatrixToImageWriter;
import com.google.zxing.common.BitMatrix;
import com.google.zxing.qrcode.QRCodeWriter;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.core.env.Environment;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Controller;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Scheduled;
import org.springframework.util.StringUtils;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import javax.servlet.http.HttpServletRequest;
import java.io.ByteArrayOutputStream;
import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.NetworkInterface;
import java.net.URLEncoder;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;
import java.util.concurrent.ConcurrentHashMap;

import com.example.sudoku.ocr.SudokuOcr;

@Controller
@RequestMapping("/fileshare")
public class FileShareController {

    private static final Logger log = LoggerFactory.getLogger(FileShareController.class);

    @Value("${fileshare.retention-hours:24}")
    private long retentionHours;

    // Track upload timestamps to support TTL cleanup
    private static final Map<String, Long> OCR_TIMES = new ConcurrentHashMap<>();

    @Value("${fileshare.upload-dir:uploads}")
    private String uploadDir;

    private final Environment env;

    // In-memory OCR store: uploadId -> 9x9 grid
    private static final java.util.Map<String, int[][]> OCR_STORE = new java.util.concurrent.ConcurrentHashMap<>();
    private static final java.util.Map<String, java.nio.file.Path> UPLOAD_PATHS = new java.util.concurrent.ConcurrentHashMap<>();
    private static final java.util.Map<String, float[][]> OCR_CONF_STORE = new java.util.concurrent.ConcurrentHashMap<>();
    private static volatile String latestUploadId;

    public FileShareController(Environment env) {
        this.env = env;
    }

    @GetMapping({"", "/"})
    public String root() {
        return "redirect:/fileshare/index.html";
    }

    @GetMapping("/meta")
    @ResponseBody
    public Map<String, String> meta(HttpServletRequest request) {
        String ip = resolveLanIp().orElseGet(() -> fallbackIp(request));
        int port = resolvePort();
        String uploadUrl = "http://" + ip + ":" + port + "/fileshare/upload-page";
        String qrEndpoint = "/fileshare/qr.png?text=" + URLEncoder.encode(uploadUrl, StandardCharsets.UTF_8);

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

    // Redirect to static mobile upload page served from resources/static/fileshare/upload.html
    @GetMapping("/upload-page")
    public String uploadPage(javax.servlet.http.HttpServletRequest request) {
        String qs = request.getQueryString();
        return "redirect:/fileshare/upload.html" + ((qs != null && !qs.isEmpty()) ? ("?" + qs) : "");
    }

    // Fetch OCR result by uploadId
    @GetMapping("/ocr/{id}")
    @ResponseBody
    public Map<String, Object> getOcrById(@PathVariable("id") String id) {
        Map<String, Object> res = new HashMap<>();
        int[][] grid = OCR_STORE.get(id);
        if (grid != null) {
            res.put("uploadId", id);
            res.put("grid", grid);
            float[][] conf = OCR_CONF_STORE.get(id);
            if (conf != null) { res.put("confidences", conf); }
            int filled = 0;
            for (int r = 0; r < 9; r++) {
                for (int c = 0; c < 9; c++) {
                    if (grid[r][c] > 0) filled++;
                }
            }
            res.put("filled", filled);
            res.put("imageUrl", "/fileshare/image/" + id);
        } else {
            // If OCR grid is absent, attempt lazy OCR now if the uploaded image exists
            Path p = UPLOAD_PATHS.get(id);
            if (p != null && java.nio.file.Files.exists(p)) {
                try {
                    com.example.sudoku.ocr.SudokuOcr.OcrResult r =
                            com.example.sudoku.ocr.SudokuOcr.extractGridAndConfFromImage(p.toString());
                    int[][] g = null;
                    if (r != null) {
                        g = r.grid;
                        OCR_STORE.put(id, g);
                        OCR_CONF_STORE.put(id, r.confidences);
                    } else {
                        g = com.example.sudoku.ocr.SudokuOcr.extractGridFromImage(p.toString());
                        OCR_STORE.put(id, g);
                    }
                    res.put("uploadId", id);
                    res.put("grid", g);
                    int filled = 0;
                    if (g != null) {
                        for (int r0 = 0; r0 < 9; r0++) {
                            for (int c0 = 0; c0 < 9; c0++) {
                                if (g[r0][c0] > 0) filled++;
                            }
                        }
                    }
                    res.put("filled", filled);
                    res.put("imageUrl", "/fileshare/image/" + id);
                    float[][] conf2 = OCR_CONF_STORE.get(id);
                    if (conf2 != null) res.put("confidences", conf2);
                } catch (Exception e) {
                    // Fallback: image-only if OCR fails
                    res.put("uploadId", id);
                    res.put("grid", null);
                    res.put("filled", 0);
                    res.put("status", "image-only"); // lets client know OCR failed but image is available
                    res.put("imageUrl", "/fileshare/image/" + id);
                }
            } else {
                res.put("error", "not-found");
            }
        }
        return res;
    }

    // Fetch the latest OCR result (if any)
    @GetMapping("/ocr/latest")
    @ResponseBody
    public Map<String, Object> getLatestOcr() {
        Map<String, Object> res = new HashMap<>();
        String id = latestUploadId;
        if (id != null) {
            res.put("uploadId", id);
            int[][] grid = OCR_STORE.get(id);
            res.put("grid", grid);
            float[][] conf = OCR_CONF_STORE.get(id);
            if (conf != null) { res.put("confidences", conf); }
            if (grid != null) {
                int filled = 0;
                for (int r = 0; r < 9; r++) {
                    for (int c = 0; c < 9; c++) {
                        if (grid[r][c] > 0) filled++;
                    }
                }
                res.put("filled", filled);
            }
            res.put("imageUrl", "/fileshare/image/" + id);
        } else {
            res.put("error", "empty");
        }
        return res;
    }

    // Serve the original uploaded image by uploadId (for optional client-side fallback/preview)
    @GetMapping(value = "/image/{id}")
    @ResponseBody
    public org.springframework.http.ResponseEntity<byte[]> getImageById(@PathVariable("id") String id) {
        try {
            java.nio.file.Path p = UPLOAD_PATHS.get(id);
            if (p == null || !java.nio.file.Files.exists(p)) {
                return org.springframework.http.ResponseEntity.notFound().build();
            }
            byte[] bytes = java.nio.file.Files.readAllBytes(p);
            String ct = java.nio.file.Files.probeContentType(p);
            if (ct == null) ct = org.springframework.http.MediaType.APPLICATION_OCTET_STREAM_VALUE;
            return org.springframework.http.ResponseEntity.ok()
                    .contentType(org.springframework.http.MediaType.parseMediaType(ct))
                    .body(bytes);
        } catch (Exception e) {
            return org.springframework.http.ResponseEntity.status(500).body(null);
        }
    }

    @PostMapping("/upload")
    public String upload(@RequestParam("file") MultipartFile file) throws Exception {
        if (file.isEmpty()) {
            return "redirect:/fileshare/upload-page?message=" + URLEncoder.encode("Please select a file.", "UTF-8");
        }
        String ct = file.getContentType();
        if (ct != null && !ct.startsWith("image/")) {
            return "redirect:/fileshare/upload-page?message=" + URLEncoder.encode("Only image files are allowed.", "UTF-8");
        }
        Files.createDirectories(Paths.get(uploadDir));
        String original = Objects.requireNonNullElse(file.getOriginalFilename(), "");
        String safeName = sanitizeFilename(original);
        if (safeName.isEmpty()) {
            safeName = "upload_" + LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyyMMdd_HHmmss"));
        }
        Path dest = Paths.get(uploadDir).resolve(safeName);
        Files.copy(file.getInputStream(), dest, StandardCopyOption.REPLACE_EXISTING);

        // Run OCR synchronously and register result by uploadId
        String uploadId = java.util.UUID.randomUUID().toString();
        long __t0 = System.currentTimeMillis();
        OCR_TIMES.put(uploadId, System.currentTimeMillis());
        UPLOAD_PATHS.put(uploadId, dest);
        try {
            int[][] grid = null;
            try {
                com.example.sudoku.ocr.SudokuOcr.OcrResult r =
                        com.example.sudoku.ocr.SudokuOcr.extractGridAndConfFromImage(dest.toString());
                if (r != null) { grid = r.grid; OCR_CONF_STORE.put(uploadId, r.confidences); }
            } catch (Exception inner) {
                // fallback handled below
            }
            if (grid == null) {
                grid = com.example.sudoku.ocr.SudokuOcr.extractGridFromImage(dest.toString());
            }
            OCR_STORE.put(uploadId, grid);
            latestUploadId = uploadId;
            // Log OCR stats
            int filled = 0;
            if (grid != null) {
                for (int r = 0; r < 9; r++) {
                    for (int c = 0; c < 9; c++) {
                        if (grid[r][c] > 0) filled++;
                    }
                }
            }
            long __dur = System.currentTimeMillis() - __t0;
            log.info("OCR uploadId={} file={} durationMs={} filledCells={}", uploadId, dest.getFileName(), __dur, filled);
        } catch (Exception ocrEx) {
            log.warn("OCR failed for uploadId={} file={} error={}", uploadId, dest.getFileName(), String.valueOf(ocrEx.getMessage()));
            // OCR failure shouldn't block upload success; leave store unchanged
        }
        String msg = "Success! File transferred.";
        String redirect = "redirect:/fileshare/upload.html?message=" + URLEncoder.encode(msg, "UTF-8") + "&uploadId=" + URLEncoder.encode(uploadId, "UTF-8");
        return redirect;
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

    @Scheduled(fixedDelayString = "${fileshare.cleanup-interval-ms:3600000}")
    public void cleanupOldFiles() {
        try {
            long cutoff = System.currentTimeMillis() - java.time.Duration.ofHours(retentionHours).toMillis();

            // Delete old files from uploads/
            try {
                Path up = Paths.get(uploadDir);
                if (Files.exists(up)) {
                    try (java.util.stream.Stream<Path> s = Files.list(up)) {
                        s.filter(p -> {
                                try { return Files.getLastModifiedTime(p).toMillis() < cutoff; }
                                catch (Exception e) { return false; }
                            })
                         .forEach(p -> { try { Files.deleteIfExists(p); } catch (Exception ignored) {} });
                    }
                }
            } catch (Exception e) {
                log.debug("Cleanup uploads error: {}", e.toString());
            }

            // Delete old debug artifacts under ocr-debug-cells/
            try {
                Path dbgRoot = Paths.get("ocr-debug-cells");
                if (Files.exists(dbgRoot)) {
                    try (java.util.stream.Stream<Path> s = Files.list(dbgRoot)) {
                        s.forEach(p -> {
                            try {
                                long lm = Files.getLastModifiedTime(p).toMillis();
                                if (lm < cutoff) {
                                    if (Files.isDirectory(p)) {
                                        try (java.util.stream.Stream<Path> inner = Files.walk(p)) {
                                            inner.sorted(java.util.Comparator.reverseOrder())
                                                 .forEach(q -> { try { Files.deleteIfExists(q); } catch (Exception ignored) {} });
                                        }
                                    } else {
                                        Files.deleteIfExists(p);
                                    }
                                }
                            } catch (Exception ignored) {}
                        });
                    }
                }
            } catch (Exception e) {
                log.debug("Cleanup debug cells error: {}", e.toString());
            }

            // Cleanup OCR_STORE entries by timestamp
            try {
                java.util.List<String> toRemove = new java.util.ArrayList<>();
                for (Map.Entry<String, Long> e : OCR_TIMES.entrySet()) {
                    if (e.getValue() < cutoff) toRemove.add(e.getKey());
                }
                for (String id : toRemove) {
                    OCR_TIMES.remove(id);
                    OCR_STORE.remove(id);
                    UPLOAD_PATHS.remove(id);
                    if (id != null && id.equals(latestUploadId)) latestUploadId = null;
                }
            } catch (Exception e) {
                log.debug("Cleanup OCR_STORE error: {}", e.toString());
            }
        } catch (Exception e) {
            log.debug("cleanupOldFiles error: {}", e.toString());
        }
    }

    @PostMapping("/clear-all")
    @ResponseBody
    public Map<String, Object> clearAll() {
        Map<String, Object> res = new HashMap<>();
        int deletedUploads = deleteDirContents(Paths.get(uploadDir));
        int deletedDebug = deleteDirContents(Paths.get("ocr-debug-cells"));
        OCR_STORE.clear();
        OCR_CONF_STORE.clear();
        UPLOAD_PATHS.clear();
        latestUploadId = null;
        res.put("status", "ok");
        res.put("deletedUploads", deletedUploads);
        res.put("deletedDebug", deletedDebug);
        return res;
    }

    private int deleteDirContents(Path dir) {
        int count = 0;
        try {
            if (Files.exists(dir)) {
                try (java.util.stream.Stream<Path> s = Files.walk(dir)) {
                    java.util.List<Path> list = s.sorted(java.util.Comparator.reverseOrder()).toList();
                    for (Path p : list) {
                        if (!p.equals(dir)) {
                            try {
                                Files.deleteIfExists(p);
                                count++;
                            } catch (Exception ignored) {}
                        }
                    }
                }
            }
        } catch (Exception e) {
            log.debug("deleteDirContents error for {}: {}", String.valueOf(dir), e.toString());
        }
        return count;
    }
}
