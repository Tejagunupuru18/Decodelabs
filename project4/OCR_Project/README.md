# 🔍 Image Text Recognition using OCR

A beginner-friendly Python project that extracts text from any image using **OpenCV** and **pytesseract** (Tesseract OCR).

---

## 📌 Project Overview

This project reads a local image file, pre-processes it to improve text visibility, and then uses the Tesseract OCR engine to extract any text present in the image. The result is printed in the terminal and saved to `output.txt`.

**Processing pipeline:**
```
Load Image → Grayscale → Gaussian Blur → Adaptive Threshold → OCR → Save Text
```

---

## 📁 Project Structure

```
OCR_Project/
├── main.py           ← full OCR pipeline (~95 lines)
├── sample_image.jpg  ← your input image (add your own)
├── output.txt        ← extracted text saved here after running
├── requirements.txt  ← Python dependencies
└── README.md         ← this file
```

---

## 🛠️ Libraries Used

| Library          | Purpose                                    |
|------------------|--------------------------------------------|
| `opencv-python`  | Load, process, and display images          |
| `pytesseract`    | Python wrapper for Google's Tesseract OCR  |
| `Pillow`         | Required internally by pytesseract         |

---

## ⚙️ Installation

### Step 1 – Install Tesseract OCR engine

Tesseract is a separate program that must be installed **before** running the project.

**Windows:**
1. Download the installer from:  
   👉 https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer (use default settings)
3. Tesseract will be added to your PATH automatically

**macOS:**
```bash
brew install tesseract
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt install tesseract-ocr
```

---

### Step 2 – Install Python dependencies

```bash
cd OCR_Project
pip install -r requirements.txt
```

---

### Step 3 – Add your image

Place any image containing text in the `OCR_Project/` folder and name it `sample_image.jpg`.

> 💡 **Tips for best results:**
> - Use images with clear, dark text on a light background
> - Avoid blurry or heavily compressed images
> - Printed documents, screenshots, or book pages work great

---

## ▶️ How to Run

```bash
cd OCR_Project
python main.py
```

---

## 📋 Expected Output

**Terminal:**
```
=======================================================
   Image Text Recognition using OCR
=======================================================
[INFO] Image loaded: sample_image.jpg  |  Size: 800x600 px
[INFO] Image pre-processing complete (grayscale → blur → threshold).
[INFO] Text extraction successful — 342 characters found.

-------------------------------------------------------
  📄  Extracted Text:
-------------------------------------------------------
Hello World!
This is a sample document.
OCR can read text from images.
-------------------------------------------------------
[INFO] Extracted text saved → output.txt
[INFO] Displaying images — press any key in the image window to close.

[DONE] OCR process completed successfully! ✅
```

**Two OpenCV windows will open:**
- `Original Image` — your input image as-is
- `Processed Image (OCR input)` — the black-and-white version fed to Tesseract

Press any key inside the image window to close both windows.

**`output.txt`** will contain the full extracted text.

---

## ⚠️ Common Errors & Fixes

| Error | Fix |
|-------|-----|
| `TesseractNotFoundError` | Install Tesseract (Step 1 above). On Windows, uncomment the `tesseract_cmd` line in `main.py` and set the correct path. |
| `Image not found` | Make sure `sample_image.jpg` is in the same folder as `main.py` |
| `No text detected` | Use a higher-quality image with larger, clearer text |

**Windows path fix** (uncomment in `main.py` if needed):
```python
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
```

---

## 🚀 Future Improvements

1. **Batch processing** — process all images in a folder at once
2. **Language support** — add `lang='fra'` or other languages to pytesseract
3. **PDF support** — extract text from PDF pages using `pdf2image`
4. **GUI** — add a file picker with Tkinter
5. **Image rotation fix** — auto-detect and correct skewed/rotated images

---

## 👨‍💻 Author

Built as a beginner-friendly OCR project template using Python 3.12+.
