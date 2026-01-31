This is a practical guide to building a **"Scan-to-Transfer"** tool using Spring Boot. This solution allows you to scan a QR code on your PC screen with your mobile, opening a direct upload link where you can select your screenshot (or any file) and transfer it instantly.

### **The Architecture**

1. **Server (Spring Boot):** Runs on your computer. It serves a webpage and handles file uploads.
2. **Connectivity:** Your PC and Mobile must be on the **same Wi-Fi network**.
3. **Discovery (QR Code):** The server detects its own Local IP (e.g., `192.168.1.5`) and generates a QR code containing the upload URL (e.g., `http://192.168.1.5:8080`).
4. **Client (Mobile Browser):** You scan the QR, the browser opens, and you select the screenshot. No app installation is required.

---

### **Step 1: Dependencies**

Add the following to your `pom.xml`. We need **Spring Web** for the server and **ZXing** for generating the QR code.

```xml
<dependencies>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-web</artifactId>
    </dependency>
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
</dependencies>

```

---

### **Step 2: Backend Implementation**

Create a controller that handles three things: detecting your IP, showing the QR code, and receiving the file.

**`FileShareController.java`**

```java
package com.example.fileshare;

import com.google.zxing.BarcodeFormat;
import com.google.zxing.client.j2se.MatrixToImageWriter;
import com.google.zxing.common.BitMatrix;
import com.google.zxing.qrcode.QRCodeWriter;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.InetAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardCopyOption;

@Controller
public class FileShareController {

    // Folder where received files are saved
    private static final String UPLOAD_DIR = "uploads/";

    @GetMapping("/")
    public String home(Model model) {
        try {
            // Automatically get the local IP address
            String ip = InetAddress.getLocalHost().getHostAddress();
            String uploadUrl = "http://" + ip + ":8080/upload-page";
            
            model.addAttribute("uploadUrl", uploadUrl);
            model.addAttribute("qrEndpoint", "/qr-code?text=" + uploadUrl);
        } catch (Exception e) {
            e.printStackTrace();
        }
        return "index"; // Serves the PC view (QR code)
    }

    // Endpoint to generate QR Code image dynamically
    @GetMapping(value = "/qr-code", produces = MediaType.IMAGE_PNG_VALUE)
    @ResponseBody
    public byte[] generateQRCode(@RequestParam String text) throws Exception {
        QRCodeWriter barcodeWriter = new QRCodeWriter();
        BitMatrix bitMatrix = barcodeWriter.encode(text, BarcodeFormat.QR_CODE, 350, 350);
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        MatrixToImageWriter.writeToStream(bitMatrix, "PNG", bos);
        return bos.toByteArray();
    }

    // The page the mobile user sees
    @GetMapping("/upload-page")
    public String uploadPage() {
        return "upload"; 
    }

    // Handle the file upload
    @PostMapping("/upload")
    public String handleFileUpload(@RequestParam("file") MultipartFile file, Model model) {
        if (file.isEmpty()) {
            model.addAttribute("message", "Please select a file.");
            return "upload";
        }
        try {
            Files.createDirectories(Paths.get(UPLOAD_DIR));
            Path destination = Paths.get(UPLOAD_DIR + file.getOriginalFilename());
            Files.copy(file.getInputStream(), destination, StandardCopyOption.REPLACE_EXISTING);
            model.addAttribute("message", "Success! File transferred to server.");
        } catch (IOException e) {
            e.printStackTrace();
            model.addAttribute("message", "Upload failed.");
        }
        return "upload";
    }
}

```

---

### **Step 3: Frontend (HTML Pages)**

Create these files inside `src/main/resources/templates/`. (Ensure you have `spring-boot-starter-thymeleaf` in dependencies or use standard HTML in `static` folder if you prefer non-template approach, but Thymeleaf is easier here for dynamic URLs).

**1. PC View: `index.html**`
(This is what you see on your computer screen).

```html
<!DOCTYPE html>
<html>
<head>
    <title>PC File Receiver</title>
    <style>
        body { font-family: sans-serif; text-align: center; padding: 50px; }
        img { border: 10px solid #f0f0f0; border-radius: 10px; }
        .url-box { margin-top: 20px; background: #eee; padding: 10px; display: inline-block; }
    </style>
</head>
<body>
    <h1>Scan to Upload Screenshot</h1>
    <p>Scan this QR code with your mobile to transfer files.</p>
    
    <img th:src="${qrEndpoint}" alt="QR Code" />

    <div class="url-box">
        Or visit manually: <b th:text="${uploadUrl}"></b>
    </div>
</body>
</html>

```

**2. Mobile View: `upload.html**`
(This is what loads on the phone).

```html
<!DOCTYPE html>
<html>
<head>
    <title>Upload Screenshot</title>
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <style>
        body { font-family: sans-serif; padding: 20px; text-align: center; }
        input[type="file"] { margin: 20px 0; padding: 20px; border: 2px dashed #ccc; width: 100%; box-sizing: border-box;}
        button { background-color: #007bff; color: white; padding: 15px 30px; border: none; font-size: 16px; border-radius: 5px; width: 100%; }
        .alert { color: green; font-weight: bold; margin-bottom: 20px; }
    </style>
</head>
<body>
    <h2>Send Screenshot to PC</h2>
    
    <div th:if="${message}" class="alert" th:text="${message}"></div>

    <form method="POST" action="/upload" enctype="multipart/form-data">
        <input type="file" name="file" accept="image/*" required>
        <br>
        <button type="submit">Transfer File</button>
    </form>
</body>
</html>

```

---

### **Step 4: Running and Troubleshooting**

1. **Start the Application:** Run your Spring Boot app.
2. **Open in Browser:** On your PC, go to `http://localhost:8080`.
* You should see a large QR Code.


3. **Scan with Mobile:**
* Use your phone camera or a QR scanner app.
* It will detect the URL (e.g., `http://192.168.1.5:8080/upload-page`).
* Click the link.


4. **Upload:**
* Tap "Choose File".
* Select "Files" or "Gallery" -> **Screenshots**.
* Tap "Transfer File".


5. **Check PC:**
* Look in the `uploads/` folder inside your project directory. Your screenshot will be there.



### **Important Network Settings**

If the mobile phone cannot load the page after scanning:

* **Firewall:** Your PC's firewall might be blocking port 8080. You may need to allow Java/OpenJDK through the firewall or temporarily turn it off to test.
* **Same Wi-Fi:** Ensure your phone isn't on 4G/5G data; it **must** be on the same Wi-Fi as the PC.
* **Client Isolation:** Some Guest Wi-Fi networks block devices from talking to each other. Use a standard home network.
